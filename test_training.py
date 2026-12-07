"""Run after adding these files to the cube folder and installing torch."""
import importlib.util
import random
import tempfile
import unittest
from collections import deque
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install torch to run training checks")
class TrainingTests(unittest.TestCase):
    def config(self):
        return dict(seed=42, start_scramble=1, max_scramble=2, max_steps=3,
                    batch_size=8, eval_every=250, eval_episodes=10)

    def test_full_resume_matches_uninterrupted_next_episode(self):
        import torch
        from train import Trainer
        from cube_env import CubeEnv
        torch.set_num_threads(2)
        trainer = Trainer(self.config())
        env = CubeEnv(max_steps=3)
        # Enough valid transitions to exercise optimizer and replay state.
        for seed in range(500):
            obs, _ = env.reset(seed=seed, options={"scramble_length": 1})
            next_obs, reward, terminated, _, _ = env.step(seed % 12)
            trainer.replay.append((obs, seed % 12, reward, next_obs, terminated))
        trainer.run_episode()
        trainer.run_episode()
        self.assertGreater(trainer.updates, 0)
        trainer.best_rates = {1: .5}
        with tempfile.TemporaryDirectory() as folder:
            trainer.save(folder)
            expected_row = trainer.run_episode()
            restored = Trainer.resume(Path(folder) / "training.pt")
            actual_row = restored.run_episode()
            self.assertEqual(actual_row, expected_row)
            self.assertEqual(restored.stage_steps, trainer.stage_steps)
            self.assertEqual(restored.updates, trainer.updates)
            self.assertEqual(list(restored.replay), list(trainer.replay))
            self.assertEqual(restored.rng.getstate(), trainer.rng.getstate())
            self.assertEqual(restored.replay_rng.getstate(), trainer.replay_rng.getstate())
            self.assertEqual(restored.scramble_rng.getstate(), trainer.scramble_rng.getstate())
            self.assertEqual(restored.best_rates, trainer.best_rates)
            for key, tensor in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.model.state_dict()[key]))
            for key, tensor in trainer.target.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.target.state_dict()[key]))

    def test_legacy_import_keeps_weights_but_resets_training(self):
        import torch
        from dqn_model import QNetwork, save_model
        from train import Trainer
        model = QNetwork()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            save_model(model, path, stage=1)
            trainer = Trainer(self.config())
            trainer.import_weights(path)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, trainer.model.state_dict()[key]))
            self.assertEqual(trainer.episode, 0)
            self.assertEqual(len(trainer.replay), 0)
            with self.assertRaisesRegex(ValueError, "init-from"):
                Trainer.resume(path)

    def test_encoding_and_checkpoint_roundtrip(self):
        import torch
        from dqn_model import QNetwork, encode, load_model, save_model
        obs = tuple(color for color in range(6) for _ in range(9))
        x = encode(obs)
        self.assertEqual(tuple(x.shape), (1, 324))
        self.assertTrue(torch.equal(x.reshape(54, 6).sum(1), torch.ones(54)))
        model = QNetwork().eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            save_model(model, path, stage=1)
            restored, metadata = load_model(path)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(x), restored(x)))
            self.assertEqual(metadata["stage"], 1)

    def test_terminal_vs_timeout_bootstrap(self):
        import torch
        from torch import nn
        from train import optimize

        class ConstantNetwork(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.values = nn.Parameter(torch.full((12,), float(value)))

            def forward(self, x):
                return self.values.unsqueeze(0).expand(x.shape[0], -1)

        model, target = ConstantNetwork(0), ConstantNetwork(2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        obs = (0,) * 54
        for terminal, expected_loss in ((True, .5), (False, 2.48)):
            replay = deque([(obs, 0, 1., obs, terminal)])
            actual = optimize(model, target, optimizer, replay, random.Random(0), 1, "cpu")
            self.assertAlmostEqual(actual, expected_loss, places=5)


if __name__ == "__main__":
    unittest.main()
