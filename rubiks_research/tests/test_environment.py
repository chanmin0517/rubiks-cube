import collections
import random
import tempfile
import unittest
from pathlib import Path
from cube_env import ACTIONS, SOLVED, PERMUTATIONS, Cube, inverse_moves
from research.common import ROOT, load_config, seed_for, write_json
from research.environment import ResearchEnv, new_episode, transition, valid_scramble
from research.prepare import build_suite, enumerate_unique, read_suite
from research.evaluate import rollout, summarize


# Hand-written outside-view strip cycles, independent of the rotation generator.
CLOCKWISE_STRIPS = (
    ((36, 37, 38), (18, 19, 20), (45, 46, 47), (27, 28, 29)),
    ((42, 43, 44), (33, 34, 35), (51, 52, 53), (24, 25, 26)),
    ((0, 3, 6), (36, 39, 42), (9, 12, 15), (53, 50, 47)),
    ((2, 5, 8), (51, 48, 45), (11, 14, 17), (38, 41, 44)),
    ((6, 7, 8), (27, 30, 33), (11, 10, 9), (26, 23, 20)),
    ((0, 1, 2), (24, 21, 18), (17, 16, 15), (29, 32, 35)),
)
CORNER_FACELETS = ((8, 27, 38), (6, 36, 20), (0, 18, 47), (2, 45, 29),
                   (11, 44, 33), (9, 26, 42), (15, 53, 24), (17, 35, 51))
EDGE_FACELETS = ((5, 28), (7, 37), (3, 19), (1, 46), (14, 34), (10, 43),
                 (12, 25), (16, 52), (41, 30), (39, 23), (50, 21), (48, 32))


def parity(permutation):
    return sum(permutation[i] > permutation[j] for i in range(len(permutation))
               for j in range(i + 1, len(permutation))) % 2


class EnvironmentValidation(unittest.TestCase):
    def test_all_six_independent_clockwise_strip_cycles(self):
        for face, strips in enumerate(CLOCKWISE_STRIPS):
            with self.subTest(face=face):
                for i, strip in enumerate(strips):
                    for source, target in zip(strip, strips[(i + 1) % 4]):
                        self.assertEqual(PERMUTATIONS[face * 2][source], target)

    def test_cubie_orientation_and_parity_invariants(self):
        corners = [tuple(SOLVED[i] for i in facelets) for facelets in CORNER_FACELETS]
        edges = [tuple(SOLVED[i] for i in facelets) for facelets in EDGE_FACELETS]
        for seed in range(40):
            cube = Cube()
            cube.scramble(60, seed=seed)
            cp, ep, co, eo = [], [], [], []
            for facelets in CORNER_FACELETS:
                colors = tuple(cube.state[i] for i in facelets)
                ori = next(i for i, color in enumerate(colors) if color in (0, 1))
                cp.append(corners.index(colors[ori:] + colors[:ori]))
                co.append(ori)
            for facelets in EDGE_FACELETS:
                colors = tuple(cube.state[i] for i in facelets)
                if colors in edges:
                    ep.append(edges.index(colors))
                    eo.append(0)
                else:
                    ep.append(edges.index(colors[::-1]))
                    eo.append(1)
            self.assertEqual(sorted(cp), list(range(8)))
            self.assertEqual(sorted(ep), list(range(12)))
            self.assertEqual(sum(co) % 3, 0)
            self.assertEqual(sum(eo) % 2, 0)
            self.assertEqual(parity(cp), parity(ep))

    def test_exact_unique_bfs_shell_counts_and_limits(self):
        records = enumerate_unique(3, 2000)
        self.assertEqual(collections.Counter(r["depth"] for r in records), {1: 12, 2: 114, 3: 1068})
        with self.assertRaises(RuntimeError):
            enumerate_unique(3, 100)

    def test_fixed_seed_suite_roundtrip_and_validation(self):
        cfg = load_config()
        cfg.update(eval_cases_per_depth=3, exhaustive_max_depth=2)
        first = build_suite(cfg)
        self.assertEqual(first, build_suite(cfg))
        self.assertTrue(all(valid_scramble(r["moves"]) for r in first["cases"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "suite.json"
            write_json(path, first)
            self.assertEqual(read_suite(path), first)
            first["cases"][0]["state"][0] = 99
            write_json(path, first)
            with self.assertRaises(ValueError):
                read_suite(path)

    def test_research_reward_terminal_and_timeout(self):
        cfg = load_config()
        cfg["max_episode_steps"] = 1
        env = ResearchEnv(cfg)
        obs, info = env.reset(seed=0, options={"scramble_length": 1})
        result = env.step(inverse_moves(info["scramble_moves"])[0])
        self.assertEqual(result[1:4], (1., True, False))
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(options={"scramble_length": 0})
        result = env.step(0)
        self.assertEqual(result[1:4], (-.01, False, True))

    def test_rollout_metrics_success_failure_and_cycles(self):
        # Deterministic scripted policies test the evaluator, not model quality.
        state = transition(SOLVED, "R")
        result = rollout(state, lambda _: 7, 30)
        self.assertTrue(result["success"])
        self.assertEqual(result["solution_steps"], 1)
        state = transition(SOLVED, "F")
        result = rollout(state, lambda _: 0, 8)
        self.assertFalse(result["success"])
        self.assertEqual(result["repeat_action_count"], 7)
        self.assertEqual(result["state_revisit_count"], 5)
        actions = iter((0, 1))
        result = rollout(state, lambda _: next(actions), 2)
        self.assertEqual(result["immediate_inverse_count"], 1)
        self.assertEqual(result["state_revisit_count"], 1)

    def test_derived_training_initializations_are_independent(self):
        seeds = {seed_for(s, "network_initialization", d) for s in (11, 22, 33, 44, 55)
                 for d in (2, 3, 4, 5)}
        self.assertEqual(len(seeds), 20)

    def test_episode_reconstruction_for_step_checkpoint(self):
        cfg = load_config()
        original, restored = ResearchEnv(cfg), ResearchEnv(cfg)
        rng = random.Random(42)
        observation, current, _ = new_episode(original, 3, rng)
        for action in (0, 4, 8):
            observation, _, terminated, truncated, _ = original.step(action)
            self.assertFalse(terminated or truncated)
            current["actions"].append(action)
        restored.reset(seed=current["scramble_seed"], options={"scramble_length": 3})
        for action in current["actions"]:
            restored.step(action)
        self.assertEqual(original.cube.state, restored.cube.state)
        self.assertEqual(original.steps, restored.steps)

    def test_config_validation_rejects_invalid_settings(self):
        cfg = load_config()
        for update in ({"train_seeds": [11, 11]}, {"eval_seed": 11}, {"total_steps": -1},
                       {"batch_size": 60000}, {"train_max_depths": [6]}):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                write_json(path, {**cfg, **update})
                with self.assertRaises(ValueError):
                    load_config(path)
