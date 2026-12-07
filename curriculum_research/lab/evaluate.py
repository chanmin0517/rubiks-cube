"""Pure Greedy evaluation; no optimizer/replay/exploration is accepted here."""
import argparse
from collections import defaultdict
from pathlib import Path
import torch
from cube_env import ACTIONS, SOLVED
from .common import (digest, environment_hash, file_hash, load_config, resolve,
                     suite_path, write_csv, write_json)
from .dqn import QNetwork, greedy
from .environment import transition
from .prepare import read_suite, check_suite_config


def rollout(state, policy, limit):
    state = tuple(state)
    if state == SOLVED:
        raise ValueError("Solved starts are excluded")
    seen, actions = {state}, []
    revisits = inverses = repeats = 0
    for _ in range(limit):
        action = policy(state)
        if actions:
            inverses += int(action == (actions[-1] ^ 1))
            repeats += int(action == actions[-1])
        actions.append(int(action))
        state = transition(state, action)
        revisits += int(state in seen)
        seen.add(state)
        if state == SOLVED:
            break
    success = state == SOLVED
    return {"success": success, "solution_moves": len(actions) if success else None,
            "actions_taken": len(actions), "state_revisits": revisits,
            "immediate_inverses": inverses, "repeated_actions": repeats,
            "timeout": not success, "failure_type": "none" if success else "revisit_timeout" if revisits else "timeout",
            "actions": actions}


def summarize(rows, maximum):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["kind"], row["depth"])].append(row)
    groups = []
    for (kind, depth), cases in sorted(grouped.items()):
        solved = [r["solution_moves"] for r in cases if r["success"]]
        groups.append({"kind": kind, "depth": depth, "n": len(cases),
                       "success_rate": len(solved) / len(cases),
                       "mean_solution_moves": sum(solved) / len(solved) if solved else None,
                       **{f"mean_{key}": sum(r[key] for r in cases) / len(cases)
                          for key in ("actions_taken", "state_revisits", "immediate_inverses", "repeated_actions")},
                       "timeout_rate": sum(r["timeout"] for r in cases) / len(cases),
                       "revisit_timeout_rate": sum(r["failure_type"] == "revisit_timeout" for r in cases) / len(cases)})
    ranges = {}
    for label, predicate in (("in_range", lambda d: d <= maximum), ("out_of_range", lambda d: d > maximum)):
        values = [r["success_rate"] for r in groups if r["kind"] == "unique_walk" and predicate(r["depth"])]
        ranges[label] = sum(values) / len(values) if values else None
    return groups, ranges


@torch.inference_mode()
def evaluate_model(model, suite, cfg, device="cpu"):
    was_training = model.training
    model.eval()
    rows = []
    try:
        for case in suite["cases"]:
            row = {k: case[k] for k in ("id", "kind", "depth", "minimum_distance")}
            row.update(rollout(case["state"], lambda state: greedy(model, state, device), cfg["eval_max_steps"]))
            rows.append(row)
    finally:
        model.train(was_training)
    return rows


def evaluation_record(rows, suite, suite_sha, cfg, method, seed, step, maximum, source_sha):
    groups, ranges = summarize(rows, maximum)
    return {"schema": "curriculum_evaluation_v1", "method": method, "seed": seed,
            "global_step": step, "budget": cfg["total_steps"], "trained_max_depth": maximum,
            "split": suite["split"], "suite_sha256": suite_sha, "config_hash": digest(cfg),
            "environment_hash": environment_hash(), "training_source_hash": source_sha,
            "policy": "greedy argmax Q; no search, exploration or action masks",
            "groups": groups, "macro_depth_success": ranges, "coverage": suite["coverage"]}


def save_evaluation(destination, rows, record):
    if Path(destination).exists():
        raise FileExistsError(f"Evaluation already exists: {destination}")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "cases.jsonl").open("w", encoding="utf-8") as handle:
        import json
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write_json(destination / "summary.json", record)
    write_csv(destination / "depth_metrics.csv", record["groups"])


def evaluate_checkpoint(checkpoint, cfg, destination=None, allow_partial=False):
    checkpoint = resolve(checkpoint)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (data.get("schema") != "curriculum_dqn_v1" or data["config"] != cfg or data["actions"] != list(ACTIONS)
            or data["environment_hash"] != environment_hash()):
        raise ValueError("Checkpoint config/environment mismatch")
    if data["global_step"] != cfg["total_steps"] and not allow_partial:
        raise ValueError("Intermediate checkpoint: use --allow-partial explicitly")
    suite_file = suite_path(cfg, "test")
    suite = read_suite(suite_file)
    check_suite_config(suite, cfg, "test")
    if suite["split"] != "test" or suite["seed"] != cfg["eval_seed"]:
        raise ValueError("Wrong final test suite")
    model = QNetwork(cfg["hidden_sizes"])
    model.load_state_dict(data["model"])
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"])
    suite_sha = file_hash(suite_file)
    if destination is None:
        destination = checkpoint.parent.parent / "evaluation" / f"test_step_{data['global_step']}_{suite_sha[:12]}"
    destination = resolve(destination)
    if destination.exists():
        raise FileExistsError(destination)
    rows = evaluate_model(model, suite, cfg)
    record = evaluation_record(rows, suite, suite_sha, cfg, data["method"], data["seed"],
                               data["global_step"], data["stage"]["max_depth"], data["source_hash"])
    record["checkpoint_sha256"] = file_hash(checkpoint)
    save_evaluation(destination, rows, record)
    print(f"Evaluation saved: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, load_config(args.config), args.output, args.allow_partial)


if __name__ == "__main__":
    main()
