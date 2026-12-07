"""Read saved evidence only. Does not call Engine.one_step or optimizer.step."""
import argparse
import gc
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

from cube_env import ACTIONS, SOLVED, Cube
from lab.common import ROOT, environment_hash, load_config, run_path, source_hash
from lab.dqn import QNetwork, encode, td_targets, epsilon_at
from lab.environment import transition, ResearchEnv
from .common import completed_rows, fresh_output, read_json, write_csv, write_json
from .qvalues import one_move_table


def log_summary(run, data):
    rows, coverage = completed_rows(run, data["global_step"])
    cfg = data["config"]
    successes = [r for r in rows if int(r["success"])]
    by_depth, by_bin = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    return_mismatches = 0
    for row in rows:
        won = int(row["success"])
        length = int(row["episode_length"])
        expected = cfg["success_reward"] + (length - 1) * cfg["step_reward"] if won else length * cfg["step_reward"]
        return_mismatches += int(not math.isclose(float(row["episode_reward"]), expected, abs_tol=1e-7))
        depth = int(row["scramble_depth"])
        boundary = ((int(row["global_step"]) - 1) // 100000 + 1) * 100000
        for target, key in ((by_depth, depth), (by_bin, boundary)):
            target[key][0] += 1
            target[key][1] += won
    transitions_covered = sum(int(r["episode_length"]) for r in rows)
    if data["current"]:
        transitions_covered += len(data["current"]["actions"])
    return {"logged_episodes": len(rows), "checkpoint_episodes": data["episodes"],
            "logged_episodes_match_checkpoint": len(rows) == data["episodes"],
            "success_episodes": len(successes),
            "success_reward_events_inferred": len(successes),
            "reward_event_inference_basis": "one terminal +1 per logged successful episode; reward formula checked against episode return",
            "return_formula_mismatches": return_mismatches,
            "transitions_covered": transitions_covered,
            "logs_cover_checkpoint_budget": transitions_covered == data["global_step"],
            "success_before_epsilon_min": sum(int(r["global_step"]) <= cfg["epsilon_decay_steps"] for r in successes),
            "success_last_100k": sum(int(r["global_step"]) > data["global_step"] - 100000 for r in successes),
            "by_scramble_depth": {str(k): {"episodes": v[0], "successes": v[1]} for k, v in sorted(by_depth.items())},
            "by_100k_steps": {str(k): {"episodes": v[0], "successes": v[1]} for k, v in sorted(by_bin.items())},
            "log_overlap": coverage}


def checkpoint_checks(data):
    cfg = data["config"]
    replay = data["replay"]
    arrays = replay["arrays"]
    size = replay["size"]
    terminated = arrays["terminated"].bool()
    rewards = arrays["rewards"]
    solved_next = (arrays["next_states"].long() == torch.tensor(SOLVED)).all(dim=1)
    positive = torch.isclose(rewards, torch.tensor(float(cfg["success_reward"])))
    first_update = math.ceil(cfg["learning_starts"] / cfg["train_frequency"]) * cfg["train_frequency"]
    expected_updates = max(0, (data["global_step"] - first_update) // cfg["train_frequency"] + 1)
    optimizer_steps = [int(s["step"]) for s in data["optimizer"]["state"].values()]
    finite = all(torch.isfinite(tensor).all().item() for tensor in data["model"].values())
    sync_due = data["global_step"] % cfg["target_update_steps"] == 0
    equal = all(torch.equal(value, data["target"][name]) for name, value in data["model"].items())
    return {"step": data["global_step"], "updates": data["updates"], "expected_updates": expected_updates,
            "update_count_matches": data["updates"] == expected_updates,
            "optimizer_step_min": min(optimizer_steps) if optimizer_steps else None,
            "optimizer_step_max": max(optimizer_steps) if optimizer_steps else None,
            "optimizer_counters_match": all(s == data["updates"] for s in optimizer_steps),
            "online_weights_finite": finite,
            "target_sync_due_at_snapshot": sync_due, "target_equals_online": equal,
            "target_snapshot_consistent": equal if sync_due else None,
            "historical_target_sync_limitation": "snapshots cannot establish every historical 1000-step copy; current code/tests checked separately",
            "epsilon_next": epsilon_at(data["global_step"], cfg),
            "epsilon_saved_matches": math.isclose(data["epsilon_schedule"]["next_epsilon"], epsilon_at(data["global_step"], cfg)),
            "actions_match": data["actions"] == list(ACTIONS),
            "source_hash_matches": data["source_hash"] == source_hash(),
            "environment_hash_matches": data["environment_hash"] == environment_hash(),
            "replay_size": size, "replay_success_transitions": int(terminated.sum()),
            "replay_success_fraction": float(terminated.float().mean()) if size else None,
            "replay_plus_success_reward": int(positive.sum()),
            "reward_terminal_mismatches": int((positive != terminated).sum()),
            "terminal_next_solved_mismatches": int((solved_next != terminated).sum()),
            "nonterminal_reward_mismatches": int((~terminated & ~torch.isclose(rewards, torch.tensor(float(cfg["step_reward"])))).sum()),
            "state_values_in_range": bool(((arrays["states"] >= 0) & (arrays["states"] <= 5)).all()),
            "replay_centers_fixed": bool((arrays["states"][:, [4, 13, 22, 31, 40, 49]].long() == torch.arange(6)).all())}


def failure_metrics(run):
    results, samples = [], []
    for summary in sorted((Path(run) / "evaluation").glob("test_step_*/summary.json")):
        meta = read_json(summary)
        if meta["global_step"] != meta["budget"]:
            continue
        counters = defaultdict(Counter)
        path = summary.parent / "cases.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["kind"] != "unique_walk":
                    continue
                c = counters[row["depth"]]
                c["cases"] += 1
                if row["success"]:
                    continue
                actions = row["actions"]
                c["failed_cases"] += 1
                c["actions"] += len(actions)
                c["adjacent_pairs"] += max(0, len(actions) - 1)
                c["identical_actions"] += sum(a == b for a, b in zip(actions, actions[1:]))
                c["inverse_actions"] += sum(b == (a ^ 1) for a, b in zip(actions, actions[1:]))
                c["revisits"] += row["state_revisits"]
                c["cycles_present"] += int(row["state_revisits"] > 0)
                if len(samples) < 3:
                    samples.append({"id": row["id"], "depth": row["depth"], "first_20_actions": [ACTIONS[a] for a in actions[:20]],
                                    "state_revisits": row["state_revisits"]})
        for depth, c in sorted(counters.items()):
            fields = ("cases", "failed_cases", "actions", "adjacent_pairs", "identical_actions", "inverse_actions", "revisits", "cycles_present")
            results.append({"depth": depth, **{key: c[key] for key in fields},
                            "failure_fraction": c["failed_cases"] / c["cases"],
                            "identical_action_ratio_failed": c["identical_actions"] / c["adjacent_pairs"] if c["adjacent_pairs"] else None,
                            "immediate_inverse_ratio_failed": c["inverse_actions"] / c["adjacent_pairs"] if c["adjacent_pairs"] else None,
                            "state_revisit_ratio_failed": c["revisits"] / c["actions"] if c["actions"] else None})
    return results, samples


def transition_encoding_checks(cfg):
    comparisons, matches = 0, True
    for seed in range(6):
        cube = Cube()
        path = cube.scramble(8, seed=seed)
        for action in range(12):
            reference = Cube()
            reference.apply(path)
            reference.move(action)
            matches &= transition(cube.state, action) == reference.state
            comparisons += 1
    tuple_state, array_state = SOLVED, np.asarray(SOLVED, dtype=np.uint8)[None, :]
    encoding_equal = torch.equal(encode(tuple_state), encode(array_state))
    expected = td_targets(torch.tensor([1., -.01]), torch.tensor([True, False]), torch.tensor([10., 2.]), .99)
    env = ResearchEnv(cfg)
    env.reset(options={"scramble_length": 0})
    _, _, terminal1, _, _ = env.step("U")
    _, reward2, terminal2, _, _ = env.step("U'")
    return {"transition_comparisons": comparisons, "all_environment_evaluation_transitions_equal": bool(matches),
            "single_eval_vs_replay_batch_encoding_equal": encoding_equal,
            "encoding_shape": list(encode(SOLVED).shape),
            "known_bellman_terminal_1_nonterminal_1_97": torch.allclose(expected, torch.tensor([1., 1.97])),
            "inverse_terminal_reward": reward2, "inverse_correctly_terminates": not terminal1 and terminal2}


def checkpoint_trajectory(run, cfg):
    rows = []
    for path in sorted((Path(run) / "checkpoints").glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = QNetwork(cfg["hidden_sizes"])
        model.load_state_dict(data["model"])
        probes = one_move_table(model, cfg)
        replay = data["replay"]["arrays"]
        rows.append({"global_step": data["global_step"],
                     "one_step_inverse_selected": sum(r["correct_selected"] for r in probes),
                     "q_greedy_mean": float(np.mean([r["q_greedy"] for r in probes])),
                     "q_correct_mean": float(np.mean([r["q_correct"] for r in probes])),
                     "q_greedy_above_bound": sum(r["q_greedy_above_global_bound"] for r in probes),
                     "replay_success_transitions": int(replay["terminated"].sum()),
                     "updates": data["updates"]})
        del data, model
    return rows


def audit(cfg, output=None, trajectory=False):
    torch.set_num_threads(cfg["torch_threads"])
    out = fresh_output(output)
    all_rows, all_q, all_failures, trajectories = [], [], [], []
    shared = transition_encoding_checks(cfg)
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            run = run_path(cfg, method, seed)
            checkpoint = run / "checkpoints/latest.pt"
            if not checkpoint.is_file():
                all_rows.append({"method": method, "seed": seed, "missing_checkpoint": True})
                continue
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if data.get("schema") != "curriculum_dqn_v1":
                raise ValueError("Unexpected checkpoint schema")
            if data["config"] != cfg or data["method"] != method or data["seed"] != seed:
                raise ValueError("Checkpoint metadata differs from selected configuration/run")
            logs = log_summary(run, data)
            checks = checkpoint_checks(data)
            model = QNetwork(data["config"]["hidden_sizes"])
            model.load_state_dict(data["model"])
            probes = one_move_table(model, data["config"])
            failures, samples = failure_metrics(run)
            item = {"method": method, "seed": seed, "logs": logs, "checks": checks,
                    "one_step_inverse_selected": sum(r["correct_selected"] for r in probes),
                    "failure_examples": samples}
            all_rows.append(item)
            all_q.extend({"method": method, "seed": seed, **r} for r in probes)
            all_failures.extend({"method": method, "seed": seed, **r} for r in failures)
            if trajectory and method == "direct":
                trajectories.extend({"method": method, "seed": seed, **r} for r in checkpoint_trajectory(run, cfg))
            print(f"{method} seed={seed}: logged_success={logs['success_episodes']}; replay_success={checks['replay_success_transitions']}; inverse_selected={item['one_step_inverse_selected']}/12", flush=True)
            del data, model
            gc.collect()
    write_json(out / "audit.json", {"shared_checks": shared, "runs": all_rows,
               "limitations": ["success-reward events are inferred from terminal episode logs and verified return formulas",
                               "saved checkpoints cannot prove every historical target sync or transient gradient",
                               "overestimated/misranked Q is measured; its unique causal origin is not established"]})
    write_csv(out / "success_experiences.csv", [{"method": r["method"], "seed": r["seed"],
              "logged_episodes": r["logs"]["logged_episodes"], "success_episodes": r["logs"]["success_episodes"],
              "success_before_epsilon_min": r["logs"]["success_before_epsilon_min"],
              "success_last_100k": r["logs"]["success_last_100k"],
              "replay_success": r["checks"]["replay_success_transitions"],
              "replay_size": r["checks"]["replay_size"],
              "one_step_correct": r["one_step_inverse_selected"]} for r in all_rows if "logs" in r])
    write_csv(out / "one_move_qvalues.csv", all_q)
    write_csv(out / "failed_episode_ratios.csv", all_failures)
    write_csv(out / "direct_q_trajectory.csv", trajectories)
    print(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    parser.add_argument("--trajectory", action="store_true", help="read existing Direct archives; 12 one-step probes per checkpoint")
    args = parser.parse_args()
    audit(load_config(args.config), args.output, args.trajectory)


if __name__ == "__main__":
    main()
