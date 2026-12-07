"""One-step greedy evaluation only: no beam search, lookahead, or action masking."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from cube_env import ACTIONS, SOLVED
from .common import (controlled_config_hash, environment_hash, file_hash, load_config,
                     resolve, write_json)
from .environment import transition
from .prepare import read_suite


def rollout(state, policy, limit):
    state = tuple(state)
    seen = {state}
    actions = []
    repeated = inverses = revisits = 0
    if state == SOLVED:
        raise ValueError("Solved starts are excluded from this evaluation")
    for step in range(1, limit + 1):
        action = int(policy(state))
        if actions:
            repeated += int(action == actions[-1])
            inverses += int(action == (actions[-1] ^ 1))
        actions.append(action)
        state = transition(state, action)
        revisits += int(state in seen)
        seen.add(state)
        if state == SOLVED:
            break
    success = state == SOLVED
    return {"success": success, "steps_taken": len(actions),
            "solution_steps": len(actions) if success else None,
            "repeat_action_count": repeated, "immediate_inverse_count": inverses,
            "state_revisit_count": revisits, "actions": actions}


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["kind"], row["depth"])].append(row)
    result = []
    for (kind, depth), cases in sorted(grouped.items()):
        solved = [r["solution_steps"] for r in cases if r["success"]]
        result.append({"kind": kind, "depth": depth, "n": len(cases),
                       "success_rate": len(solved) / len(cases),
                       "mean_solution_steps": sum(solved) / len(solved) if solved else None,
                       **{f"mean_{key}": sum(r[key] for r in cases) / len(cases) for key in
                          ("steps_taken", "repeat_action_count", "immediate_inverse_count", "state_revisit_count")}})
    return result


def evaluate_run(folder, suite_path, allow_partial=False):
    import torch
    from .dqn import QNetwork, greedy
    folder = Path(folder)
    checkpoint_path = folder / "checkpoints/latest.pt"
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if data.get("schema") != 2 or data["actions"] != list(ACTIONS) or data["environment_hash"] != environment_hash():
        raise ValueError("Checkpoint/environment mismatch")
    cfg = data["config"]
    if not allow_partial and data["step"] != cfg["total_steps"]:
        raise ValueError("Incomplete budget; finish training or explicitly pass --allow-partial")
    suite = read_suite(suite_path)
    if suite["eval_seed"] != cfg["eval_seed"] or suite["eval_max_depth"] != cfg["eval_max_depth"]:
        raise ValueError("Suite and training config evaluation settings disagree")
    if suite["eval_cases_per_depth"] != cfg["eval_cases_per_depth"] or suite["exhaustive_max_depth"] != cfg["exhaustive_max_depth"]:
        raise ValueError("Suite sample counts/exhaustive coverage differ from config")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"])
    model = QNetwork(cfg["hidden_sizes"])
    model.load_state_dict(data["model"])
    model.eval()
    suite_sha = file_hash(suite_path)
    destination = folder / "evaluations" / f"{suite_sha[:12]}_step{data['step']}"
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists: {destination}")
    checkpoint_sha = file_hash(checkpoint_path)
    rows = []
    # Every model receives EXACTLY the same stored state, in the same order.
    for i, case in enumerate(suite["cases"]):
        record = {k: case[k] for k in ("id", "kind", "depth", "known_min_depth")}
        record.update(rollout(case["state"], lambda state: greedy(model, state), cfg["max_episode_steps"]))
        rows.append(record)
        if (i + 1) % 1000 == 0:
            print(f"Evaluated {i + 1}/{len(suite['cases'])}", flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    report = {"schema": 1, "max_train_depth": data["max_depth"], "seed": data["seed"],
              "train_step": data["step"], "budget": cfg["total_steps"],
              "config_hash": controlled_config_hash(cfg), "suite_sha256": suite_sha,
              "training_source_hash": data["source_hash"],
              "checkpoint_sha256": checkpoint_sha, "environment_hash": environment_hash(),
              "policy": "greedy Q argmax; first index breaks ties; no search/action restrictions",
              "groups": summarize(rows)}
    write_json(destination / "summary.json", report)
    print(json.dumps(report, indent=2))
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate_run(resolve(args.run), resolve(cfg["suite_path"]), args.allow_partial)


if __name__ == "__main__":
    main()
