"""DQN with legacy weight import and full episode-boundary training resume."""
import argparse
import csv
import math
import random
import signal
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from cube_env import CubeEnv
from dqn_model import ACTIONS, QNetwork, encode, greedy_action, load_model, save_model
from evaluate import evaluate


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def optimize(model, target, optimizer, replay, rng, batch_size, device, gamma=.99):
    states, actions, rewards, next_states, terminal = zip(*rng.sample(list(replay), batch_size))
    actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    terminal = torch.tensor(terminal, dtype=torch.float32, device=device)
    current = model(encode(states, device)).gather(1, actions).squeeze(1)
    with torch.no_grad():
        future = target(encode(next_states, device)).max(dim=1).values
        expected = rewards + gamma * (1 - terminal) * future
    loss = F.smooth_l1_loss(current, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return loss.item()


class Trainer:
    def __init__(self, config, device="cpu"):
        self.config = dict(config)
        self.device = device
        torch.manual_seed(config["seed"])
        self.rng = random.Random(config["seed"])
        self.replay_rng = random.Random(config["seed"] + 1)
        self.scramble_rng = random.Random(config["seed"] + 2)
        self.model = QNetwork().to(device)
        self.target = QNetwork().to(device)
        self.target.load_state_dict(self.model.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        self.replay = deque(maxlen=50_000)
        self.stage = config["start_scramble"]
        self.episode = self.total_steps = self.updates = self.stage_steps = 0
        self.loss = None
        self.best_rates = {}

    def import_weights(self, path):
        loaded, _ = load_model(path, self.device)
        self.model.load_state_dict(loaded.state_dict())
        self.target.load_state_dict(loaded.state_dict())

    def run_episode(self):
        # A seeded reset per episode means no hidden environment RNG state
        # needs saving at the episode boundary.
        env = CubeEnv(max_steps=self.config["max_steps"])
        depth = self.stage if self.rng.random() < .8 else self.rng.randint(1, self.stage)
        obs, _ = env.reset(seed=self.scramble_rng.randrange(2**63),
                           options={"scramble_length": depth})
        episode_return = 0.0
        success = env.is_solved()
        epsilon = .05 + .95 * math.exp(-self.stage_steps / 15_000)
        if not success:
            for _ in range(self.config["max_steps"]):
                epsilon = .05 + .95 * math.exp(-self.stage_steps / 15_000)
                action = (self.rng.randrange(12) if self.rng.random() < epsilon
                          else greedy_action(self.model, obs, self.device))
                next_obs, reward, terminated, truncated, _ = env.step(action)
                self.replay.append((obs, action, reward, next_obs, terminated))
                obs = next_obs
                episode_return += reward
                self.total_steps += 1
                self.stage_steps += 1
                if len(self.replay) >= max(500, self.config["batch_size"]) and self.total_steps % 4 == 0:
                    self.loss = optimize(self.model, self.target, self.optimizer, self.replay,
                                         self.replay_rng, self.config["batch_size"], self.device)
                    self.updates += 1
                    if self.updates % 250 == 0:
                        self.target.load_state_dict(self.model.state_dict())
                if terminated or truncated:
                    success = terminated
                    break
        self.episode += 1
        return (self.episode, depth, env.steps, episode_return, int(success), epsilon,
                "" if self.loss is None else self.loss)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_model(self.model, folder / "latest.pt", episode=self.episode, stage=self.stage,
                   total_steps=self.total_steps, seed=self.config["seed"],
                   max_steps=self.config["max_steps"])
        payload = {
            "training_format": 1, "actions": list(ACTIONS), "config": self.config,
            "model_state": self.model.state_dict(), "target_state": self.target.state_dict(),
            "optimizer_state": self.optimizer.state_dict(), "replay": list(self.replay),
            "stage": self.stage, "episode": self.episode, "total_steps": self.total_steps,
            "updates": self.updates, "stage_steps": self.stage_steps,
            "loss": self.loss, "best_rates": self.best_rates,
            "rng": self.rng.getstate(), "replay_rng": self.replay_rng.getstate(),
            "scramble_rng": self.scramble_rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device == "cuda" else [],
        }
        temporary = folder / "training.pt.tmp"
        torch.save(payload, temporary)
        temporary.replace(folder / "training.pt")

    @classmethod
    def resume(cls, path, device="cpu"):
        # CPU loading keeps random-generator byte tensors on CPU. Model and
        # optimizer state are moved by load_state_dict to the selected device.
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("training_format") != 1 or data.get("actions") != list(ACTIONS):
            raise ValueError("Use --resume with training.pt; use --init-from for old latest.pt")
        trainer = cls(data["config"], device)
        trainer.model.load_state_dict(data["model_state"])
        trainer.target.load_state_dict(data["target_state"])
        trainer.optimizer.load_state_dict(data["optimizer_state"])
        trainer.replay.extend(data["replay"])
        for name in ("stage", "episode", "total_steps", "updates", "stage_steps", "loss", "best_rates"):
            setattr(trainer, name, data[name])
        for name in ("rng", "replay_rng", "scramble_rng"):
            getattr(trainer, name).setstate(data[name])
        torch.set_rng_state(data["torch_rng"])
        if device == "cuda" and data["cuda_rng"]:
            torch.cuda.set_rng_state_all(data["cuda_rng"])
        return trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=positive, default=5000,
                        help="number of ADDITIONAL episodes for this invocation")
    parser.add_argument("--max-scramble", type=positive)
    parser.add_argument("--start-scramble", type=positive)
    parser.add_argument("--max-steps", type=positive)
    parser.add_argument("--batch-size", type=positive)
    parser.add_argument("--eval-every", type=positive)
    parser.add_argument("--eval-episodes", type=positive)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--init-from", help="import weights, start a new optimizer/replay")
    sources.add_argument("--resume", help="restore the full training.pt checkpoint")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(2)
    defaults = dict(seed=42, start_scramble=1, max_scramble=1, max_steps=30,
                    batch_size=64, eval_every=250, eval_episodes=100)
    if args.resume:
        try:
            trainer = Trainer.resume(args.resume, args.device)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        # Preserve training settings. Only the curriculum cap can be raised.
        for name in defaults:
            value = getattr(args, name)
            if name != "max_scramble" and value is not None and value != trainer.config[name]:
                parser.error(f"--resume restores {name}={trainer.config[name]}; omit this override")
        if args.max_scramble is not None:
            if args.max_scramble < trainer.config["max_scramble"]:
                parser.error("--max-scramble may only be increased when resuming")
            trainer.config["max_scramble"] = args.max_scramble
        folder = Path(args.output) if args.output else Path(args.resume).resolve().parent
        append = True
        if folder.resolve() != Path(args.resume).resolve().parent and any(
                (folder / name).exists() for name in ("latest.pt", "training.pt", "training.csv")):
            parser.error("The new --output already contains another run; choose an empty folder.")
        print(f"Resumed episode={trainer.episode}, depth={trainer.stage}, "
              f"replay={len(trainer.replay)}, updates={trainer.updates}", flush=True)
    else:
        config = {name: getattr(args, name) if getattr(args, name) is not None else value
                  for name, value in defaults.items()}
        if config["batch_size"] > 50_000:
            parser.error("batch-size must be <= 50000")
        if config["start_scramble"] > config["max_scramble"]:
            parser.error("start-scramble must be <= max-scramble")
        trainer = Trainer(config, args.device)
        if args.init_from:
            trainer.import_weights(args.init_from)
            print("Imported model weights; optimizer/replay/exploration start fresh.", flush=True)
        folder = Path(args.output or ("runs_continued" if args.init_from else "runs"))
        append = False
    if not append and any((folder / name).exists() for name in ("latest.pt", "training.pt", "training.csv")):
        parser.error("Output already contains a run. Choose a new --output or use --resume.")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"device={args.device}; output={folder.resolve()}", flush=True)
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("Stop requested; finishing current episode/evaluation, then saving.", flush=True)

    log = folder / "training.csv"
    write_header = not log.exists() or log.stat().st_size == 0
    if append and log.exists():
        # A crash may leave CSV rows newer than the last saved checkpoint.
        with log.open(newline="", encoding="utf-8") as source:
            rows = list(csv.reader(source))
        kept = [row for row in rows if row and (row[0] == "episode" or
                (len(row) == 7 and row[0].isdigit() and int(row[0]) <= trainer.episode))]
        temporary_log = log.with_suffix(".csv.tmp")
        with temporary_log.open("w", newline="", encoding="utf-8") as destination:
            csv.writer(destination).writerows(kept)
        temporary_log.replace(log)
    final_episode = trainer.episode + args.episodes
    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(("episode", "scramble", "steps", "return", "success", "epsilon", "loss"))
            while trainer.episode < final_episode:
                row = trainer.run_episode()
                writer.writerow(row)
                if trainer.episode % 50 == 0:
                    handle.flush()
                    print(f"episode={trainer.episode} depth={trainer.stage} epsilon={row[5]:.3f} "
                          f"steps={trainer.total_steps} loss={trainer.loss}", flush=True)
                if trainer.episode % trainer.config["eval_every"] == 0 or trainer.episode == final_episode:
                    result = evaluate(trainer.model, trainer.stage, trainer.config["eval_episodes"],
                                      trainer.config["max_steps"], seed=100_000, device=trainer.device)
                    print(f"eval depth={trainer.stage} success={result['success_rate']:.1%} "
                          f"mean_steps_success={result['mean_steps_success']}", flush=True)
                    if result["success_rate"] > trainer.best_rates.get(trainer.stage, -1):
                        trainer.best_rates[trainer.stage] = result["success_rate"]
                        save_model(trainer.model, folder / f"best_depth_{trainer.stage}.pt",
                                   episode=trainer.episode, stage=trainer.stage,
                                   success_rate=result["success_rate"])
                    if result["success_rate"] >= .9 and trainer.stage < trainer.config["max_scramble"]:
                        trainer.stage += 1
                        trainer.stage_steps = 0
                        print(f"Curriculum -> depth {trainer.stage}", flush=True)
                    trainer.save(folder)
                    handle.flush()
                if stop_requested:
                    break
            trainer.save(folder)
            print(f"Saved episode={trainer.episode}: latest.pt + training.pt", flush=True)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    # Unexpected exceptions leave the previous complete checkpoint intact.


if __name__ == "__main__":
    main()
