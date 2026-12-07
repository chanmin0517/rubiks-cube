import argparse
import csv
import importlib.metadata
import json
import platform
import signal
from pathlib import Path
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from .common import (digest, environment_hash, file_hash, load_config, resolve, run_path,
                     source_hash, suite_path, write_json)
from .engine import Engine
from .evaluate import evaluate_model, evaluation_record
from .prepare import read_suite, check_suite_config


def train(cfg, method, seed, resume=None):
    folder = run_path(cfg, method, seed)
    development_path = suite_path(cfg, "development")
    development = read_suite(development_path)
    check_suite_config(development, cfg, "development")
    if development["seed"] != cfg["development_seed"] or development["split"] != "development":
        raise ValueError("Wrong development suite")
    development_sha = file_hash(development_path)
    if resume:
        if not folder.is_dir():
            raise FileNotFoundError("Resume requires its existing run directory")
        engine = Engine.restore(resolve(resume), cfg, method, seed)
        if engine.global_step >= cfg["total_steps"]:
            raise ValueError("Budget already completed")
        future = list((folder / "checkpoints").glob("step_*.pt"))
        if any(int(p.stem.split("_")[1]) > engine.global_step for p in future):
            raise ValueError("Newer archived checkpoints exist; refusing to overwrite a later trajectory")
    else:
        if folder.exists():
            raise FileExistsError(f"Existing run protected: {folder}; choose --resume or a new experiments_root")
        engine = Engine(cfg, method, seed)
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "checkpoints").mkdir()
        (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        write_json(folder / "manifest.json", {"method": method, "seed": seed, "config_hash": digest(cfg),
                   "environment_hash": environment_hash(), "source_hash": source_hash(),
                   "initial_seed": engine.initial_seed,
                   "initial_weights_hash": digest([p.detach().cpu().tolist() for p in engine.model.parameters()]),
                   "python": platform.python_version(),
                   "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "tensorboard", "PyYAML")},
                   "preserved_across_stages": ["online", "target", "optimizer", "replay", "global_step", "epsilon", "rng"],
                   "sampling": "uniform episode walk depth 1..current maximum, conditioned on unsolved starts",
                   "replay_policy": "retain FIFO experiences including earlier stages", "budget_unit": "environment actions"})
    # A resume starts a NEW log session; no previous log is truncated/replaced.
    sessions = folder / "logs"
    sessions.mkdir(exist_ok=True)
    index = 0
    while (sessions / f"session_{index:03d}").exists():
        index += 1
    session = sessions / f"session_{index:03d}"
    session.mkdir()
    writer = SummaryWriter(str(folder / "tensorboard" / session.name))
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("Stopping after the current transition/evaluation; checkpoint will be saved.", flush=True)

    previous = signal.signal(signal.SIGINT, request_stop)

    def save(archive=False):
        engine.save(folder / "checkpoints/latest.pt")
        if archive:
            path = folder / "checkpoints" / f"step_{engine.global_step}.pt"
            engine.save(path, exclusive=True)
        write_json(folder / "status.json", {"global_step": engine.global_step, "budget": cfg["total_steps"],
                   "complete": engine.global_step == cfg["total_steps"], "stage": engine.learned_phase,
                   "next_stage": engine.phase, "stage_step": engine.global_step - engine.learned_phase["start"],
                   "episodes": engine.episodes, "updates": engine.updates, "replay_size": engine.replay.size})

    def evaluate_development():
        path = folder / "development" / f"step_{engine.global_step}.json"
        if path.exists():
            # Resume at an already measured step: protect previous evaluation.
            return
        rows = evaluate_model(engine.model, development, cfg, cfg["device"])
        record = evaluation_record(rows, development, development_sha, cfg, method, seed,
                                   engine.global_step, engine.learned_phase["max_depth"], source_hash())
        write_json(path, record, exclusive=True)
        for group in record["groups"]:
            writer.add_scalar(f"development/success_depth_{group['depth']}", group["success_rate"], engine.global_step)

    episode_fields = ["episode", "global_step", "stage", "stage_step", "max_depth", "scramble_depth",
                      "episode_reward", "episode_length", "success", "end_reason"]
    progress_fields = ["global_step", "stage", "stage_step", "max_depth", "epsilon", "td_loss", "mean_q", "updates", "replay_size"]
    try:
        with (session / "episodes.csv").open("w", newline="", encoding="utf-8") as ep_file, \
             (session / "progress.csv").open("w", newline="", encoding="utf-8") as progress_file:
            ep_writer = csv.DictWriter(ep_file, fieldnames=episode_fields)
            progress_writer = csv.DictWriter(progress_file, fieldnames=progress_fields)
            ep_writer.writeheader()
            progress_writer.writeheader()
            if engine.global_step == 0 and cfg["evaluate_initial"]:
                evaluate_development()
            while engine.global_step < cfg["total_steps"] and not stop:
                record = engine.one_step()
                if record["episode"]:
                    ep_writer.writerow(record["episode"])
                    for key in ("episode_reward", "episode_length"):
                        writer.add_scalar(f"episode/{key}", record["episode"][key], engine.global_step)
                if engine.global_step % cfg["log_every"] == 0 or record["stage_boundary"]:
                    progress_writer.writerow({k: record[k] for k in progress_fields})
                    for key in ("epsilon", "td_loss", "mean_q", "max_depth", "stage_step"):
                        if record[key] is not None:
                            writer.add_scalar(f"train/{key}", record[key], engine.global_step)
                    ep_file.flush()
                    progress_file.flush()
                    print({k: record[k] for k in progress_fields}, flush=True)
                at_end = engine.global_step == cfg["total_steps"]
                if engine.global_step % cfg["checkpoint_every"] == 0 or record["stage_boundary"] or at_end:
                    # Same archive cadence for both methods + curriculum boundaries.
                    save(archive=True)
                if engine.global_step % cfg["evaluation_every"] == 0 or record["stage_boundary"] or at_end:
                    evaluate_development()  # Never increments the training step counter.
                    writer.flush()
            save(archive=False)
    finally:
        writer.close()
        signal.signal(signal.SIGINT, previous)
    print(f"Saved {method} seed={seed}: {engine.global_step}/{cfg['total_steps']} environment steps")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--method", choices=("direct", "curriculum"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", help="new experiment's full checkpoint path")
    args = parser.parse_args()
    train(load_config(args.config), args.method, args.seed, args.resume)


if __name__ == "__main__":
    main()
