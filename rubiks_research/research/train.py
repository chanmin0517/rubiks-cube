"""Fixed maximum-depth DQN. Importing this module does not start training."""
import argparse
import importlib.metadata
import json
import os
import platform
import random
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from cube_env import ACTIONS
from .common import (PROTOCOL, ROOT, controlled_config_hash, digest, environment_hash,
                     load_config, run_path, seed_for, write_json)
from .dqn import QNetwork, ReplayBuffer, epsilon_at, greedy, update
from .environment import ResearchEnv, new_episode


def source_hash():
    paths = [ROOT / "cube_env.py", *sorted((ROOT / "research").glob("*.py"))]
    return digest({str(p.relative_to(ROOT)): p.read_text(encoding="utf-8-sig") for p in paths})


def atomic_checkpoint(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def train(cfg, max_depth, seed, resume=False):
    if max_depth not in cfg["train_max_depths"] or seed not in cfg["train_seeds"]:
        raise ValueError("Select max_depth/train seed from the shared configuration")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; set device=cpu in the shared config")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.backends.cudnn.benchmark = False
    initial_seed = seed_for(seed, "network_initialization", max_depth)
    torch.manual_seed(initial_seed)
    model = QNetwork(cfg["hidden_sizes"]).to(cfg["device"])
    target = QNetwork(cfg["hidden_sizes"]).to(cfg["device"])
    target.load_state_dict(model.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    replay = ReplayBuffer(cfg["replay_capacity"], seed_for(seed, "replay", max_depth))
    depth_rng = random.Random(seed_for(seed, "training_depth", max_depth))
    seed_rng = random.Random(seed_for(seed, "training_scramble", max_depth))
    action_rng = random.Random(seed_for(seed, "exploration", max_depth))
    env = ResearchEnv(cfg)
    folder = run_path(cfg, max_depth, seed)
    checkpoint_path = folder / "checkpoints/latest.pt"
    step = episodes = updates = 0
    rejected_starts = 0
    depth_counts = {d: 0 for d in range(1, max_depth + 1)}
    current = None
    obs = None
    episode_return = 0.
    last_loss = None
    if resume:
        data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (data.get("schema") != 2 or data["config"] != cfg or data["max_depth"] != max_depth
                or data["seed"] != seed or data["environment_hash"] != environment_hash()
                or data["source_hash"] != source_hash()):
            raise ValueError("Resume requires the identical config, environment and research source")
        model.load_state_dict(data["model"])
        target.load_state_dict(data["target"])
        optimizer.load_state_dict(data["optimizer"])
        replay.load_state_dict(data["replay"])
        for rng, name in ((depth_rng, "depth_rng"), (seed_rng, "seed_rng"), (action_rng, "action_rng")):
            rng.setstate(data[name])
        torch.set_rng_state(data["torch_rng"])
        if cfg["device"] == "cuda":
            torch.cuda.set_rng_state_all(data["cuda_rng"])
        step, episodes, updates = data["step"], data["episodes"], data["updates"]
        current, episode_return = data["current"], data["episode_return"]
        depth_counts, rejected_starts = data["depth_counts"], data["rejected_starts"]
        last_loss = data["last_loss"]
        if current is not None:
            obs, _ = env.reset(seed=current["scramble_seed"], options={"scramble_length": current["depth"]})
            for action in current["actions"]:
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    raise ValueError("Checkpoint contains an ended current episode")
        if step >= cfg["total_steps"]:
            raise ValueError("This run already consumed its configured training budget")
        # Keep earlier full-budget history only up to the committed checkpoint.
        for filename, field in (("episodes.jsonl", "end_step"), ("progress.jsonl", "step")):
            path = folder / filename
            if path.exists():
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                path.write_text("".join(json.dumps(r) + "\n" for r in rows if r[field] <= step), encoding="utf-8")
    else:
        # Every condition starts with its OWN independently seeded network.
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "checkpoints").mkdir()
        write_json(folder / "config.json", cfg)
        write_json(folder / "manifest.json", {
            "max_depth": max_depth, "seed": seed, "network_seed": initial_seed,
            "initial_parameters_hash": digest([p.detach().cpu().tolist() for p in model.parameters()]),
            "config_hash": controlled_config_hash(cfg), "environment_hash": environment_hash(),
            "source_hash": source_hash(), "protocol": PROTOCOL,
            "python": platform.python_version(), "torch": str(torch.__version__),
            "packages": {p: importlib.metadata.version(p) for p in ("numpy", "torch", "tensorboard")},
            "sampling": "uniform episode depth 1..max_depth, constrained walks, reject solved starts",
            "budget_unit": "environment step (one quarter-turn action)",
        })
    stop = False
    import signal

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("Stop requested; committing current step then checkpointing.", flush=True)

    previous = signal.signal(signal.SIGINT, request_stop)
    writer = SummaryWriter(str(folder / "tensorboard"), purge_step=step + 1 if resume else None)
    print(f"Fresh={not resume} D={max_depth} seed={seed} step={step}/{cfg['total_steps']} -> {folder}", flush=True)

    def save():
        atomic_checkpoint(checkpoint_path, {
            "schema": 2, "actions": list(ACTIONS), "config": cfg,
            "max_depth": max_depth, "seed": seed, "step": step, "episodes": episodes,
            "updates": updates, "environment_hash": environment_hash(), "source_hash": source_hash(),
            "model": model.state_dict(), "target": target.state_dict(),
            "optimizer": optimizer.state_dict(), "replay": replay.state_dict(),
            "depth_rng": depth_rng.getstate(), "seed_rng": seed_rng.getstate(),
            "action_rng": action_rng.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if cfg["device"] == "cuda" else [],
            "current": current, "episode_return": episode_return,
            "depth_counts": depth_counts, "rejected_starts": rejected_starts, "last_loss": last_loss,
        })
        write_json(folder / "status.json", {"step": step, "budget": cfg["total_steps"],
                   "complete": step == cfg["total_steps"], "episodes": episodes, "updates": updates,
                   "depth_episode_counts": depth_counts, "rejected_solved_starts": rejected_starts})

    try:
        with (folder / "episodes.jsonl").open("a", encoding="utf-8") as episode_log, \
             (folder / "progress.jsonl").open("a", encoding="utf-8") as progress_log:
            while step < cfg["total_steps"] and not stop:
                if current is None:
                    depth = depth_rng.randint(1, max_depth)
                    obs, current, rejected = new_episode(env, depth, seed_rng, cfg["reset_attempt_limit"])
                    rejected_starts += rejected
                    depth_counts[depth] += 1
                    episode_return = 0.
                epsilon = epsilon_at(step, cfg)
                action = (action_rng.randrange(12) if action_rng.random() < epsilon
                          else greedy(model, obs, cfg["device"]))
                next_obs, reward, terminated, truncated, _ = env.step(action)
                replay.add(obs, action, reward, next_obs, terminated)
                current["actions"].append(action)
                obs = next_obs
                step += 1
                episode_return += reward
                if step >= cfg["learning_starts"] and step % cfg["train_frequency"] == 0:
                    last_loss = update(model, target, optimizer, replay, cfg, cfg["device"])
                    updates += 1
                if step % cfg["target_update_steps"] == 0:
                    target.load_state_dict(model.state_dict())
                if terminated or truncated:
                    episodes += 1
                    record = {"episode": episodes, "end_step": step, "depth": current["depth"],
                              "steps": env.steps, "return": episode_return, "success": terminated,
                              "truncated": truncated}
                    episode_log.write(json.dumps(record) + "\n")
                    writer.add_scalar("episode/return", episode_return, step)
                    writer.add_scalar("episode/success", float(terminated), step)
                    writer.add_scalar("episode/scramble_depth", current["depth"], step)
                    current, obs = None, None
                if step % cfg["log_every"] == 0:
                    record = {"step": step, "episodes": episodes, "epsilon": epsilon,
                              "loss": last_loss, "updates": updates, "replay_size": replay.size}
                    progress_log.write(json.dumps(record) + "\n")
                    writer.add_scalar("train/epsilon", epsilon, step)
                    writer.add_scalar("train/replay_size", replay.size, step)
                    if last_loss is not None:
                        writer.add_scalar("train/loss", last_loss, step)
                    episode_log.flush()
                    progress_log.flush()
                    print(record, flush=True)
                if step % cfg["checkpoint_every"] == 0:
                    save()
                    writer.flush()
            save()
    finally:
        writer.close()
        signal.signal(signal.SIGINT, previous)
    print(f"Saved {step} environment steps; complete={step == cfg['total_steps']}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--max-depth", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(load_config(args.config), args.max_depth, args.seed, args.resume)


if __name__ == "__main__":
    main()
