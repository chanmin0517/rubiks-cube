import copy
import contextlib
import csv
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from cube_env import ACTIONS, SOLVED, Cube
from lab.common import load_config, validate, suite_path, run_path, file_hash
from lab.dqn import QNetwork, ReplayBuffer, encode, epsilon_at, greedy, td_targets
from lab.engine import Engine
from lab.evaluate import evaluate_model, evaluate_checkpoint, rollout
from lab.prepare import prepare, build_suite, read_suite, walk_states, bfs_shells
from lab.report import mean_ci, build_report
from lab.schedule import phase_at


def tiny_config(root):
    cfg = load_config()
    cfg.update(experiments_root=str(root), total_steps=20, train_seeds=[22], direct_max_depth=5,
               curriculum_stages=[{"max_depth": i, "steps": 4} for i in range(1, 6)],
               hidden_sizes=[8], replay_capacity=32, batch_size=4, learning_starts=4,
               train_frequency=1, target_update_steps=8, epsilon_decay_steps=16,
               max_episode_steps=3, eval_max_steps=4, log_every=4, checkpoint_every=10,
               evaluation_every=10, evaluate_initial=False, eval_max_depth=6,
               eval_cases_per_depth=2, development_cases_per_depth=1,
               enumerate_walk_depth=2, exhaustive_max_depth=0)
    return validate(cfg)


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_requested_defaults_and_fixed_schedules(self):
        cfg = load_config()
        self.assertEqual(cfg["total_steps"], 1_000_000)
        self.assertEqual(cfg["train_seeds"], [22, 42, 123])
        self.assertEqual((cfg["batch_size"], cfg["replay_capacity"], cfg["eval_max_steps"]), (128, 100000, 100))
        self.assertEqual(sum(s["steps"] for s in cfg["curriculum_stages"]), cfg["total_steps"])
        self.assertEqual([phase_at(s, "curriculum", cfg)["max_depth"]
                          for s in (0, 200000, 400000, 600000, 800000)], [2, 4, 6, 8, 10])
        self.assertTrue(all(phase_at(s, "direct", cfg)["max_depth"] == 10 for s in (0, 200000, 999999)))
        self.assertEqual(epsilon_at(200000, cfg), epsilon_at(200001, cfg))
        changed = copy.deepcopy(cfg)
        changed["curriculum_stages"][0]["steps"] -= 1
        with self.assertRaises(ValueError):
            validate(changed)

    def test_encoding_shape_bellman_target_and_replay_ownership(self):
        x = encode(SOLVED)
        self.assertEqual(tuple(x.shape), (1, 324))
        self.assertEqual(tuple(QNetwork([8])(x).shape), (1, 12))
        values = td_targets(torch.tensor([1., -.01]), torch.tensor([True, False]), torch.tensor([9., 2.]), .99)
        self.assertTrue(torch.allclose(values, torch.tensor([1., 1.97])))
        replay = ReplayBuffer(3, 1)
        state = list(SOLVED)
        replay.add(state, 0, 1., SOLVED, True)
        state[0] = 5
        self.assertEqual(replay.states[0, 0], 0)
        for a in (1, 2, 3):
            replay.add(SOLVED, a, -.01, SOLVED, False)
        self.assertEqual(set(replay.actions.tolist()), {1, 2, 3})
        restored = ReplayBuffer(3, 99)
        restored.load_state_dict(replay.state_dict())
        for a, b in zip(replay.sample(3, "cpu"), restored.sample(3, "cpu")):
            self.assertTrue(torch.equal(a, b))

    def test_paired_fresh_initialization_and_stage_continuity(self):
        cfg = tiny_config("unused")
        direct, curriculum = Engine(cfg, "direct", 22), Engine(cfg, "curriculum", 22)
        self.assertIsNot(direct.model, curriculum.model)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(direct.model.parameters(), curriculum.model.parameters())))
        identities = tuple(id(x) for x in (curriculum.model, curriculum.target, curriculum.optimizer, curriculum.replay))
        for _ in range(4):
            record = curriculum.one_step()
        self.assertTrue(record["stage_boundary"])
        self.assertEqual(curriculum.phase["max_depth"], 2)
        self.assertEqual(curriculum.replay.size, 4)
        self.assertEqual(identities, tuple(id(x) for x in (curriculum.model, curriculum.target, curriculum.optimizer, curriculum.replay)))
        saved = [p.clone() for p in curriculum.model.parameters()]
        # Accessing next-stage metadata cannot reset weights or target/optimizer.
        _ = curriculum.phase
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(saved, curriculum.model.parameters())))
        curriculum.one_step()
        self.assertEqual(curriculum.replay.size, 5)
        self.assertEqual(curriculum.global_step, 5)
        self.assertAlmostEqual(epsilon_at(curriculum.global_step, cfg), .703125)

    def test_full_checkpoint_reproduces_next_updates(self):
        cfg = tiny_config("unused")
        original = Engine(cfg, "curriculum", 22)
        for _ in range(9):
            original.one_step()
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(original.model.parameters(), original.target.parameters())))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            original.save(path)
            expected = [original.one_step() for _ in range(3)]
            restored = Engine.restore(path, cfg, "curriculum", 22)
            actual = [restored.one_step() for _ in range(3)]
            self.assertEqual(actual, expected)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original.model.parameters(), restored.model.parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original.target.parameters(), restored.target.parameters())))
            self.assertEqual(original.replay.rng.getstate(), restored.replay.rng.getstate())
            self.assertTrue(np.array_equal(original.replay.states[:original.replay.size], restored.replay.states[:restored.replay.size]))

    def test_unique_suites_and_low_depth_complete_coverage(self):
        self.assertEqual(len(walk_states(1)), 12)
        self.assertEqual(len(walk_states(2)), 114)
        self.assertEqual(len(walk_states(3)), 1080)
        self.assertEqual(Counter(r["depth"] for r in bfs_shells(3)), {1: 12, 2: 114, 3: 1068})
        cfg = tiny_config("unused")
        cfg.update(eval_cases_per_depth=1000)
        suite = build_suite(cfg)
        self.assertEqual(suite["coverage"]["1"]["actual"], 12)
        self.assertEqual(suite["coverage"]["2"]["actual"], 114)
        self.assertTrue(suite["coverage"]["2"]["complete"])
        for depth in range(1, cfg["eval_max_depth"] + 1):
            states = [tuple(c["state"]) for c in suite["cases"] if c["kind"] == "unique_walk" and c["depth"] == depth]
            self.assertEqual(len(states), len(set(states)))

    def test_evaluation_is_pure_greedy_and_counts_failures(self):
        cfg = tiny_config("unused")
        engine = Engine(cfg, "direct", 22)
        for parameter in engine.model.parameters():
            with torch.no_grad():
                parameter.zero_()
        with torch.no_grad():
            engine.model.net[-1].bias[7] = 1.
        cube = Cube()
        cube.move("R")
        suite = {"cases": [{"id": "unit", "kind": "unique_walk", "depth": 1,
                             "minimum_distance": None, "state": list(cube.state)}]}
        before = [p.clone() for p in engine.model.parameters()]
        torch_rng = torch.get_rng_state().clone()
        rows = evaluate_model(engine.model, suite, cfg)
        self.assertTrue(rows[0]["success"])
        self.assertEqual(rows[0]["actions"], [7])
        self.assertTrue(engine.model.training)
        self.assertEqual((engine.global_step, engine.replay.size, engine.updates), (0, 0, 0))
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) and b.grad is None for a, b in zip(before, engine.model.parameters())))
        cube.reset()
        cube.move("F")
        result = rollout(cube.state, lambda _: 0, 8)
        self.assertTrue(result["timeout"])
        self.assertEqual(result["state_revisits"], 5)
        self.assertEqual(result["repeated_actions"], 7)

    def test_confidence_intervals(self):
        self.assertIsNone(mean_ci([.5])["ci_low"])
        stats = mean_ci([.3, .5, .7])
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["std"], .2)
        self.assertLess(stats["ci_low"], stats["mean"])
        self.assertGreater(stats["ci_high"], stats["mean"])

    def test_isolated_tiny_pipeline_and_graph_files(self):
        # UNIT SMOKE ONLY: two tiny 20-step networks, NOT the 1M-step study.
        from lab.train import train
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            cfg = tiny_config(Path(folder) / "unit_smoke_not_research")
            prepare(cfg)
            suite_sha = file_hash(suite_path(cfg, "test"))
            for method in ("direct", "curriculum"):
                run = train(cfg, method, 22)
                status = json.loads((run / "status.json").read_text())
                self.assertEqual(status["global_step"], 20)
                self.assertTrue(status["complete"])
                evaluate_checkpoint(run / "checkpoints/latest.pt", cfg)
            self.assertEqual(file_hash(suite_path(cfg, "test")), suite_sha)
            report = build_report(cfg)
            self.assertTrue((report / "final_depth_comparison.csv").is_file())
            self.assertTrue((report / "final_unique_walk_success_rate.png").is_file())
            self.assertTrue((report / "reward_learning_curves.png").is_file())
            self.assertTrue((report / "development_success_learning_curves.png").is_file())
            self.assertTrue((report / "stage_transition_changes.png").is_file())
            self.assertTrue((report / "seed_distribution.png").is_file())
            with self.assertRaises(FileExistsError):
                train(cfg, "direct", 22)

    def test_cli_resume_keeps_prior_logs_and_matches_full_run(self):
        import signal
        from unittest.mock import patch
        from lab.train import train
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            cfg = tiny_config(Path(folder) / "resume_unit_test")
            prepare(cfg)
            original_step = Engine.one_step

            def stop_at_seven(engine):
                record = original_step(engine)
                if engine.global_step == 7:
                    signal.raise_signal(signal.SIGINT)
                return record

            with patch.object(Engine, "one_step", stop_at_seven):
                run = train(cfg, "direct", 22)
            checkpoint = run / "checkpoints/latest.pt"
            self.assertEqual(Engine.restore(checkpoint).global_step, 7)
            old_log = (run / "logs/session_000/episodes.csv").read_bytes()
            train(cfg, "direct", 22, resume=checkpoint)
            self.assertEqual(old_log, (run / "logs/session_000/episodes.csv").read_bytes())
            self.assertTrue((run / "logs/session_001/progress.csv").is_file())
            restored = Engine.restore(checkpoint)
            uninterrupted = Engine(cfg, "direct", 22)
            for _ in range(cfg["total_steps"]):
                uninterrupted.one_step()
            self.assertEqual(restored.global_step, cfg["total_steps"])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(restored.model.parameters(), uninterrupted.model.parameters())))
