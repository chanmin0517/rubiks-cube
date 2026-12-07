import csv
import json
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from cube_env import SOLVED, Cube
from lab.common import load_config, source_hash
from lab.dqn import encode, ReplayBuffer
from lab.engine import Engine
from diagnostics.audit import log_summary, failure_metrics, checkpoint_checks, transition_encoding_checks
from diagnostics.common import fresh_output
from diagnostics.plan import configs
from diagnostics.qvalues import one_move_table
from diagnostics.stages import full_test_commands


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_log_dedup_reward_counts_and_budget_coverage(self):
        cfg = load_config()
        first = {"global_step": 1, "success": 1, "episode_length": 1,
                 "episode_reward": 1., "scramble_depth": 1}
        second = {"global_step": 4, "success": 0, "episode_length": 3,
                  "episode_reward": -.03, "scramble_depth": 4}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            for name, rows in (("session_000", [first, second]), ("session_001", [second])):
                path = run / "logs" / name
                path.mkdir(parents=True)
                with (path / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(first))
                    writer.writeheader()
                    writer.writerows(rows)
            result = log_summary(run, {"config": cfg, "global_step": 4, "episodes": 2, "current": None})
            self.assertEqual(result["success_episodes"], 1)
            self.assertEqual(result["success_reward_events_inferred"], 1)
            self.assertEqual(result["return_formula_mismatches"], 0)
            self.assertTrue(result["logs_cover_checkpoint_budget"])
            self.assertEqual(result["log_overlap"]["duplicate_steps"], 1)

    def test_one_move_q_ranks_and_purity(self):
        states = []
        for action in range(12):
            cube = Cube()
            cube.move(action)
            states.append(cube.state)

        class LookupPolicy(nn.Module):
            def forward(self, x):
                result = torch.zeros((x.shape[0], 12))
                for row, observation in enumerate(x.reshape(-1, 54, 6).argmax(2).tolist()):
                    index = states.index(tuple(observation))
                    result[row, index ^ 1] = 1.
                return result

        model = LookupPolicy()
        model.train()
        before = torch.get_rng_state().clone()
        rows = one_move_table(model, load_config())
        self.assertEqual(sum(r["correct_selected"] for r in rows), 12)
        self.assertTrue(all(r["correct_inverse_really_solves"] and r["correct_rank"] == 1 for r in rows))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_failure_ratios_have_explicit_denominators(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evaluation/test_step_unit"
            path.mkdir(parents=True)
            (path / "summary.json").write_text(json.dumps({"global_step": 4, "budget": 4}))
            rows = [{"id": "unit_success", "kind": "unique_walk", "depth": 1, "success": True,
                     "actions": [1], "state_revisits": 0},
                    {"id": "unit_failure", "kind": "unique_walk", "depth": 2, "success": False,
                     "actions": [0, 1, 0, 0], "state_revisits": 2}]
            (path / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result, _ = failure_metrics(folder)
            self.assertEqual(result[0]["failed_cases"], 0)
            self.assertIsNone(result[0]["state_revisit_ratio_failed"])
            self.assertAlmostEqual(result[1]["identical_action_ratio_failed"], 1 / 3)
            self.assertAlmostEqual(result[1]["immediate_inverse_ratio_failed"], 2 / 3)
            self.assertAlmostEqual(result[1]["state_revisit_ratio_failed"], .5)

    def test_matching_direct4_plan_changes_no_other_hyperparameters(self):
        cfg = load_config()
        plans = configs(cfg)
        permitted = {"experiment", "experiments_root", "direct_max_depth", "curriculum_stages"}
        self.assertTrue(all(plans["direct4_current.yaml"][k] == value for k, value in cfg.items() if k not in permitted))
        self.assertEqual(plans["direct4_current.yaml"]["direct_max_depth"], 4)
        self.assertEqual(plans["direct4_current.yaml"]["total_steps"], 1000000)
        self.assertEqual(plans["direct10_slow_epsilon.yaml"]["epsilon_decay_steps"], 1000000)

    def test_stage_commands_are_print_only_and_complete(self):
        commands = full_test_commands(load_config())
        self.assertEqual(len(commands), 15)
        self.assertTrue(all("--allow-partial" in c and "--output" in c for c in commands))
        self.assertIn("step_200000.pt", commands[0])
        self.assertIn("step_1000000.pt", commands[-1])

    def test_readonly_probes_and_output_protection(self):
        cfg = load_config()
        before = source_hash()
        checks = transition_encoding_checks(cfg)
        self.assertTrue(checks["all_environment_evaluation_transitions_equal"])
        self.assertTrue(checks["single_eval_vs_replay_batch_encoding_equal"])
        self.assertTrue(checks["known_bellman_terminal_1_nonterminal_1_97"])
        self.assertEqual(before, source_hash())
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                fresh_output(folder)

    def test_checkpoint_checks_detect_inconsistent_terminal_labels(self):
        cfg = load_config()
        engine = Engine(cfg, "direct", cfg["train_seeds"][0])
        cube = Cube()
        cube.move("R")
        engine.replay.add(cube.state, 7, 1., SOLVED, True)
        data = engine.state_dict()
        valid = checkpoint_checks(data)
        self.assertEqual(valid["replay_success_transitions"], 1)
        self.assertEqual(valid["terminal_next_solved_mismatches"], 0)
        data["replay"]["arrays"]["terminated"][0] = False
        invalid = checkpoint_checks(data)
        self.assertEqual(invalid["reward_terminal_mismatches"], 1)
        self.assertEqual(invalid["terminal_next_solved_mismatches"], 1)

    def test_real_engine_target_period_and_no_target_gradients(self):
        cfg = load_config()
        cfg.update(total_steps=4, direct_max_depth=2, curriculum_stages=[{"max_depth": 2, "steps": 4}],
                   hidden_sizes=[8], replay_capacity=8, batch_size=2, learning_starts=2,
                   train_frequency=1, target_update_steps=4)
        engine = Engine(cfg, "direct", cfg["train_seeds"][0])
        initial = [p.clone() for p in engine.target.parameters()]
        for _ in range(3):
            engine.one_step()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(initial, engine.target.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, engine.model.parameters())))
        self.assertTrue(all(p.grad is None for p in engine.target.parameters()))
        engine.one_step()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(engine.model.parameters(), engine.target.parameters())))
