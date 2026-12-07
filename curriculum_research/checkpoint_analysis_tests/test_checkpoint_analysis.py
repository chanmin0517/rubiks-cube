import unittest
import numpy as np
import torch
from cube_env import ACTIONS, Cube, SOLVED
from lab.dqn import QNetwork, greedy
from lab.evaluate import rollout
from lab.environment import transition
from checkpoint_analysis.fast_eval import PULL, evaluate_cases, metrics
from checkpoint_analysis.run import parameter_hash
from checkpoint_analysis.report import stats, weighted_overall


class CheckpointAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def cases(self):
        rows = []
        for index in range(24):
            cube = Cube()
            cube.scramble(index % 6 + 1, seed=index + 42)
            if cube.is_solved():
                continue
            rows.append({"id": str(index), "kind": "unique_walk", "depth": index % 6 + 1, "state": list(cube.state)})
        return rows

    def test_vector_transition_is_canonical_for_every_action(self):
        cube = Cube()
        cube.scramble(12, seed=42)
        array = np.asarray(cube.state, dtype=np.uint8)
        for action in range(12):
            self.assertEqual(tuple(array[PULL[action]]), transition(cube.state, action))

    def test_cached_batch_and_scalar_match_original_rollout(self):
        torch.manual_seed(22)
        model = QNetwork([16])
        cases = self.cases()
        before = parameter_hash(model.state_dict())
        reference = [rollout(c["state"], lambda state: greedy(model, state), 20) for c in cases]
        for backend in ("scalar", "batch"):
            rows, info = evaluate_cases(model, cases, limit=20, backend=backend, batch_size=7)
            for original, new in zip(reference, rows):
                for key in ("success", "solution_moves", "actions_taken", "state_revisits", "immediate_inverses", "repeated_actions", "timeout", "actions"):
                    self.assertEqual(original[key], new[key])
            self.assertTrue(info["every_action_simulated"])
        self.assertTrue(model.training)
        self.assertEqual(before, parameter_hash(model.state_dict()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_ratio_and_timeout_definitions(self):
        rows = [{"id": "x", "kind": "unique_walk", "depth": 2, "success": False,
                 "solution_moves": None, "actions_taken": 4, "state_revisits": 2,
                 "immediate_inverses": 2, "repeated_actions": 1, "timeout": True}]
        result = metrics(rows)[0]
        self.assertEqual(result["success_rate"], 0)
        self.assertIsNone(result["mean_solution_moves"])
        self.assertEqual(result["state_revisit_ratio"], .5)
        self.assertAlmostEqual(result["immediate_inverse_ratio"], 2/3)
        self.assertEqual(result["timeout_rate"], 1.)

    def test_last_allowed_action_success_and_exact_tie(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((len(x), 12))
        cube = Cube()
        cube.move("U'")
        rows, _ = evaluate_cases(Constant(), [{"id": "unit", "kind": "unique_walk", "depth": 1,
                                             "state": list(cube.state)}], limit=1)
        self.assertTrue(rows[0]["success"])
        self.assertFalse(rows[0]["timeout"])
        self.assertEqual(rows[0]["actions"], [0])

    def test_macro_and_micro_are_not_confused(self):
        # Mathematical unit fixture, not experimental model scores.
        groups=[{"kind":"unique_walk","depth":1,"n_cases":12,"successes":12,"success_rate":1.,
                 "mean_actions":1.,"mean_solution_moves":1.,"state_revisit_ratio":0.,"immediate_inverse_ratio":None},
                {"kind":"unique_walk","depth":2,"n_cases":114,"successes":0,"success_rate":0.,
                 "mean_actions":100.,"mean_solution_moves":None,"state_revisit_ratio":.9,"immediate_inverse_ratio":.8}]
        result=weighted_overall(groups,maximum=1)
        self.assertEqual(result["macro_success"],.5)
        self.assertAlmostEqual(result["micro_success"],12/126)
        self.assertEqual(result["mean_solution_moves"],1.)
        self.assertEqual(result["in_current_range_macro"],1.)
        self.assertEqual(result["out_current_range_macro"],0.)

    def test_seed_std_and_single_seed_ci(self):
        self.assertIsNone(stats([.5])["ci_low"])
        values=stats([.1,.2,.3])
        self.assertEqual(values["n"],3)
        self.assertAlmostEqual(values["mean"],.2)
        self.assertAlmostEqual(values["std"],.1)
