import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cube_env import SOLVED
from research.common import load_config, seed_for
from research.dqn import QNetwork, ReplayBuffer, encode, epsilon_at, greedy, td_targets, update
from research.report import mean_ci
from research.train import atomic_checkpoint


class DQNValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_encoding_network_and_epsilon(self):
        x = encode(SOLVED)
        self.assertEqual(tuple(x.shape), (1, 324))
        self.assertTrue(torch.equal(x.reshape(54, 6).sum(1), torch.ones(54)))
        model = QNetwork([16])
        self.assertEqual(tuple(model(x).shape), (1, 12))
        cfg = load_config()
        self.assertEqual(epsilon_at(0, cfg), 1.)
        self.assertAlmostEqual(epsilon_at(cfg["epsilon_decay_steps"], cfg), .05)
        self.assertAlmostEqual(epsilon_at(2 * cfg["epsilon_decay_steps"], cfg), .05)

    def test_replay_ring_owns_data_and_restores_sampling(self):
        replay = ReplayBuffer(3, 42)
        state = list(SOLVED)
        replay.add(state, 0, 1., SOLVED, True)
        state[0] = 5
        self.assertEqual(replay.states[0, 0], 0)
        for action in (1, 2, 3):
            replay.add(SOLVED, action, -.01, SOLVED, False)
        self.assertEqual(replay.size, 3)
        self.assertEqual(set(replay.actions.tolist()), {1, 2, 3})
        restored = ReplayBuffer(3, 999)
        restored.load_state_dict(replay.state_dict())
        for a, b in zip(replay.sample(3, "cpu"), restored.sample(3, "cpu")):
            self.assertTrue(torch.equal(a, b))

    def test_bellman_terminal_vs_truncation(self):
        targets = td_targets(torch.tensor([1., -.01]), torch.tensor([True, False]),
                             torch.tensor([10., 2.]), .99)
        self.assertTrue(torch.allclose(targets, torch.tensor([1., 1.97])))

    def test_one_optimizer_update_target_frozen_and_checkpoint(self):
        cfg = load_config()
        cfg.update(batch_size=4, hidden_sizes=[16])
        torch.manual_seed(42)
        model, target = QNetwork([16]), QNetwork([16])
        target.load_state_dict(model.state_dict())
        replay = ReplayBuffer(8, 42)
        for action in range(8):
            replay.add(SOLVED, action, 1., SOLVED, True)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        target_before = {k: v.clone() for k, v in target.state_dict().items()}
        before = {k: v.clone() for k, v in model.state_dict().items()}
        loss = update(model, target, optimizer, replay, cfg, "cpu")
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
        self.assertTrue(all(torch.equal(v, target.state_dict()[k]) for k, v in target_before.items()))
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            atomic_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "replay": replay.state_dict(), "rng": random.Random(1).getstate()})
            saved = torch.load(path, map_location="cpu", weights_only=True)
            restored = QNetwork([16])
            restored.load_state_dict(saved["model"])
            self.assertEqual(greedy(model, SOLVED), greedy(restored, SOLVED))
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.001)
            restored_optimizer.load_state_dict(saved["optimizer"])
            restored_replay = ReplayBuffer(8, 0)
            restored_replay.load_state_dict(saved["replay"])
            # Equal next update validates optimizer momentum + replay RNG restore.
            update(model, target, optimizer, replay, cfg, "cpu")
            update(restored, target, restored_optimizer, restored_replay, cfg, "cpu")
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), restored.parameters())))

    def test_confidence_interval_uses_seed_means(self):
        self.assertIsNone(mean_ci([.5])["ci_low"])
        stats = mean_ci([.5, .5, .5])
        self.assertEqual(stats["n_seeds"], 3)
        self.assertEqual(stats["ci_low"], .5)
        self.assertEqual(stats["ci_high"], .5)
        stats = mean_ci([.2, .4, .6, .8, 1.])
        self.assertAlmostEqual(stats["mean"], .6)
        self.assertLess(stats["ci_low"], .6)
        self.assertGreater(stats["ci_high"], .6)

    def test_tensorboard_event_and_no_fabricated_report(self):
        from torch.utils.tensorboard import SummaryWriter
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from research.report import build_report
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "unit_test_events"
            with SummaryWriter(str(log)) as writer:
                writer.add_scalar("unit_test/value", 0.125, 1)
            reader = EventAccumulator(str(log))
            reader.Reload()
            self.assertEqual(reader.Scalars("unit_test/value")[0].value, .125)
            cfg = load_config()
            cfg["artifacts_root"] = str(Path(folder) / "no_runs")
            with self.assertRaises(FileNotFoundError):
                build_report(cfg)
            self.assertFalse((Path(cfg["artifacts_root"]) / "reports").exists())
