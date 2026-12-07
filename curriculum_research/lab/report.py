"""Analyse measured runs only. Tests use isolated fixtures, not experiment data."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from .common import digest, load_config, resolve, run_path, write_csv, write_json


METRICS = ("success_rate", "mean_solution_moves", "mean_actions_taken", "mean_state_revisits",
           "mean_immediate_inverses", "mean_repeated_actions", "timeout_rate", "revisit_timeout_rate")


def mean_ci(values):
    from scipy.stats import t
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean = statistics.mean(values)
    if len(values) == 1:
        return {"n": 1, "mean": mean, "std": None, "ci_low": None, "ci_high": None}
    std = statistics.stdev(values)
    margin = float(t.ppf(.975, len(values) - 1)) * std / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "std": std, "ci_low": mean - margin, "ci_high": mean + margin}


def depth_summary(reports):
    grouped = defaultdict(list)
    for report in reports:
        for group in report["groups"]:
            grouped[(report["method"], report["global_step"], group["kind"], group["depth"])].append(group)
    rows = []
    for (method, step, kind, depth), groups in sorted(grouped.items()):
        if len({g["n"] for g in groups}) != 1:
            raise ValueError("Different case counts cannot be aggregated")
        for metric in METRICS:
            rows.append({"method": method, "global_step": step, "kind": kind, "depth": depth,
                         "metric": metric, "cases_per_seed": groups[0]["n"],
                         **mean_ci([g[metric] for g in groups])})
    return rows


def build_report(cfg, allow_missing=False):
    root = resolve(cfg["experiments_root"])
    final, dev, missing = [], [], []
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            folder = run_path(cfg, method, seed)
            matches = list((folder / "evaluation").glob("test_step_*/summary.json"))
            completed = []
            for path in matches:
                report = json.loads(path.read_text(encoding="utf-8"))
                if report["global_step"] == cfg["total_steps"]:
                    completed.append(report)
            if len(completed) > 1:
                raise ValueError("Multiple final evaluations; isolate experiment suites")
            if not completed:
                missing.append([method, seed])
            else:
                final.extend(completed)
            for path in (folder / "development").glob("step_*.json"):
                dev.append(json.loads(path.read_text(encoding="utf-8")))
    if not final:
        raise FileNotFoundError("No actual final evaluations; no results/plots were fabricated")
    if missing and not allow_missing:
        raise ValueError(f"Missing final runs: {missing}; use --allow-missing only for explicitly partial reporting")
    for field in ("suite_sha256", "environment_hash", "training_source_hash", "global_step"):
        if len({r[field] for r in final}) != 1:
            raise ValueError(f"Final evaluations differ in {field}")
    if {r["config_hash"] for r in final + dev} != {digest(cfg)}:
        raise ValueError("Config mismatch")
    if dev and len({r["suite_sha256"] for r in dev}) != 1:
        raise ValueError("Development suites differ")
    if dev and len({r["training_source_hash"] for r in final + dev}) != 1:
        raise ValueError("Training source changed across compared measurements")
    if dev and len({r["environment_hash"] for r in final + dev}) != 1:
        raise ValueError("Environment changed between development and final evaluations")
    destination = root / "reports"
    index = 1
    while (destination / f"report_{index:03d}").exists():
        index += 1
    destination = destination / f"report_{index:03d}"
    destination.mkdir(parents=True, exist_ok=False)
    final_rows = depth_summary(final)
    dev_rows = depth_summary(dev)
    write_csv(destination / "final_depth_comparison.csv", final_rows)
    write_csv(destination / "development_learning_curves.csv", dev_rows)
    per_seed = [{"method": r["method"], "seed": r["seed"], "global_step": r["global_step"], **g}
                for r in final for g in r["groups"]]
    write_csv(destination / "per_seed.csv", per_seed)
    ranges, ranges_aggregated = [], []
    for report in final:
        for label, predicate in (("in_range", lambda d: d <= cfg["direct_max_depth"]),
                                 ("out_of_range", lambda d: d > cfg["direct_max_depth"])):
            values = [g["success_rate"] for g in report["groups"]
                      if g["kind"] == "unique_walk" and predicate(g["depth"])]
            ranges.append({"method": report["method"], "seed": report["seed"], "range": label,
                           "macro_success": statistics.mean(values) if values else None})
    write_csv(destination / "ranges_per_seed.csv", ranges)
    for method in ("direct", "curriculum"):
        for label in ("in_range", "out_of_range"):
            ranges_aggregated.append({"method": method, "range": label,
                **mean_ci([r["macro_success"] for r in ranges if r["method"] == method and r["range"] == label])})
    write_csv(destination / "range_comparison.csv", ranges_aggregated)
    paired = []
    for depth in range(1, cfg["eval_max_depth"] + 1):
        lookup = {(r["method"], r["seed"]): g["success_rate"] for r in final for g in r["groups"]
                  if g["kind"] == "unique_walk" and g["depth"] == depth}
        differences = [lookup[("curriculum", s)] - lookup[("direct", s)] for s in cfg["train_seeds"]
                       if ("curriculum", s) in lookup and ("direct", s) in lookup]
        paired.append({"depth": depth, "effect": "curriculum_minus_direct", **mean_ci(differences)})
    write_csv(destination / "paired_success_differences.csv", paired)
    # Compare OLD easy depths at the boundary vs first later dev check and end
    # of the following stage. These are observed changes, not isolated causal effects.
    stage_changes = []
    boundary = 0
    for i, stage in enumerate(cfg["curriculum_stages"][:-1]):
        boundary += stage["steps"]
        next_end = boundary + cfg["curriculum_stages"][i + 1]["steps"]
        for seed in cfg["train_seeds"]:
            before = next((r for r in dev if r["method"] == "curriculum" and r["seed"] == seed
                           and r["global_step"] == boundary), None)
            later = sorted((r for r in dev if r["method"] == "curriculum" and r["seed"] == seed
                            and boundary < r["global_step"] <= next_end), key=lambda r: r["global_step"])
            if before and later:
                comparisons = [(later[0], "first_later_eval")]
                if later[-1]["global_step"] == next_end:
                    comparisons.append((later[-1], "following_stage_end"))
                for after, label in comparisons:
                    pre = {g["depth"]: g["success_rate"] for g in before["groups"] if g["kind"] == "unique_walk"}
                    for g in after["groups"]:
                        if g["kind"] == "unique_walk" and g["depth"] <= stage["max_depth"]:
                            stage_changes.append({"seed": seed, "from_depth": stage["max_depth"],
                                 "to_depth": cfg["curriculum_stages"][i + 1]["max_depth"],
                                 "boundary_step": boundary, "after_step": after["global_step"], "comparison": label,
                                 "eval_depth": g["depth"], "before_success": pre[g["depth"]],
                                 "after_success": g["success_rate"], "delta": g["success_rate"] - pre[g["depth"]]})
    write_csv(destination / "stage_changes.csv", stage_changes)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def save_figure(fig, name):
        fig.tight_layout()
        fig.savefig(destination / f"{name}.png", dpi=170)
        fig.savefig(destination / f"{name}.pdf")
        plt.close(fig)

    for kind in ("unique_walk", "exhaustive"):
        for metric, ylabel in (("success_rate", "Success rate"), ("mean_solution_moves", "Moves on successful cases"),
                               ("mean_state_revisits", "State revisits per episode"),
                               ("timeout_rate", "Timeout failure rate"),
                               ("revisit_timeout_rate", "Revisit-associated timeout rate"),
                               ("mean_repeated_actions", "Repeated identical actions"),
                               ("mean_immediate_inverses", "Immediate inverse actions")):
            subset = [r for r in final_rows if r["kind"] == kind and r["metric"] == metric]
            if not subset:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for method in ("direct", "curriculum"):
                rows = sorted((r for r in subset if r["method"] == method), key=lambda r: r["depth"])
                if not rows:
                    continue
                x = [r["depth"] for r in rows]
                y = [np.nan if r["mean"] is None else r["mean"] for r in rows]
                line, = ax.plot(x, y, "o-", label=method)
                ax.fill_between(x, [np.nan if r["ci_low"] is None else r["ci_low"] for r in rows],
                                [np.nan if r["ci_high"] is None else r["ci_high"] for r in rows], alpha=.14, color=line.get_color())
            ax.set(xlabel="Scramble walk length" if kind == "unique_walk" else "Exact shortest QTM distance",
                   ylabel=ylabel, title=f"Final {kind}: seed mean and 95% t CI")
            if metric in ("success_rate", "timeout_rate"):
                ax.set_ylim(0, 1.02)
            ax.grid(alpha=.25)
            ax.legend()
            save_figure(fig, f"final_{kind}_{metric}")
    # All evaluation depths have a learning curve panel, from DEVELOPMENT only.
    if dev_rows:
        columns = 3
        nrows = math.ceil(cfg["eval_max_depth"] / columns)
        fig, axes = plt.subplots(nrows, columns, figsize=(12, nrows * 2.3), squeeze=False)
        for depth in range(1, cfg["eval_max_depth"] + 1):
            ax = axes.flat[depth - 1]
            for method in ("direct", "curriculum"):
                rows = sorted((r for r in dev_rows if r["method"] == method and r["kind"] == "unique_walk"
                               and r["depth"] == depth and r["metric"] == "success_rate"), key=lambda r: r["global_step"])
                ax.plot([r["global_step"] for r in rows], [r["mean"] for r in rows], label=method)
            ax.set(title=f"Depth {depth}", ylim=(0, 1.02))
            stage_end = 0
            for stage in cfg["curriculum_stages"][:-1]:
                stage_end += stage["steps"]
                ax.axvline(stage_end, color="grey", alpha=.3, linestyle=":")
        for ax in list(axes.flat)[cfg["eval_max_depth"]:]:
            ax.set_visible(False)
        axes.flat[0].legend()
        fig.supxlabel("Training environment steps (evaluation actions excluded)")
        fig.supylabel("Development success rate")
        save_figure(fig, "development_success_learning_curves")
    reward_bins = defaultdict(list)
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            episodes = {}
            for path in sorted((run_path(cfg, method, seed) / "logs").glob("session_*/episodes.csv")):
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        episodes[int(row["global_step"])] = row
            bins = defaultdict(list)
            for step, row in episodes.items():
                if row["end_reason"] in ("success", "time_limit") and step <= cfg["total_steps"]:
                    end = ((step - 1) // cfg["log_every"] + 1) * cfg["log_every"]
                    bins[end].append(float(row["episode_reward"]))
            for end, values in bins.items():
                reward_bins[(method, end)].append(statistics.mean(values))
    reward_rows = [{"method": method, "global_step": step, **mean_ci(values)}
                   for (method, step), values in sorted(reward_bins.items())]
    write_csv(destination / "reward_learning_curves.csv", reward_rows)
    if reward_rows:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for method in ("direct", "curriculum"):
            rows = [r for r in reward_rows if r["method"] == method]
            ax.plot([r["global_step"] for r in rows], [r["mean"] for r in rows], label=method)
        ax.set(xlabel="Training steps", ylabel="Mean completed-episode reward", title="Reward by episode-end step bins")
        ax.legend()
        save_figure(fig, "reward_learning_curves")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for i, method in enumerate(("direct", "curriculum")):
        rows = [r for r in ranges if r["method"] == method and r["range"] == "out_of_range" and r["macro_success"] is not None]
        if rows:
            ax.boxplot([[r["macro_success"] for r in rows]], positions=[i], widths=.35)
            for j, row in enumerate(rows):
                x = i + (j - (len(rows) - 1) / 2) * .05
                ax.scatter(x, row["macro_success"])
                ax.annotate(str(row["seed"]), (x, row["macro_success"]), xytext=(4, 3), textcoords="offset points")
    ax.set(xticks=[0, 1], xticklabels=["direct", "curriculum"], ylim=(0, 1.02),
           ylabel="Macro out-of-range success", title="Individual training seeds (labels)")
    save_figure(fig, "seed_distribution")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for method in ("direct", "curriculum"):
        rows = [r for r in ranges_aggregated if r["method"] == method]
        ax.plot([0, 1], [next((r["mean"] for r in rows if r["range"] == label), np.nan)
                        for label in ("in_range", "out_of_range")], "o-", label=method)
    ax.set(xticks=[0, 1], xticklabels=["Common training range", "Common out-of-range"],
           ylabel="Macro depth success", ylim=(0, 1.02))
    ax.legend()
    save_figure(fig, "in_vs_out_range")
    if stage_changes:
        grouped = defaultdict(list)
        for row in stage_changes:
            if row["comparison"] == "following_stage_end":
                grouped[(row["from_depth"], row["to_depth"], row["seed"])].append(row["delta"])
        by_stage = defaultdict(list)
        for (before, after, seed), values in grouped.items():
            by_stage[(before, after)].append(statistics.mean(values))
        stage_rows = [{"from_depth": a, "to_depth": b, **mean_ci(v)} for (a, b), v in sorted(by_stage.items())]
        write_csv(destination / "stage_change_summary.csv", stage_rows)
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.bar([f"{r['from_depth']} -> {r['to_depth']}" for r in stage_rows], [r["mean"] for r in stage_rows])
        ax.axhline(0, color="black", linewidth=.8)
        ax.set(ylabel="Change in earlier-depth macro success", title="Before expansion vs end of following stage")
        save_figure(fig, "stage_transition_changes")
    write_json(destination / "report_metadata.json", {"missing_final_conditions": missing,
               "test_suite_sha256": final[0]["suite_sha256"],
               "ci": "95% Student t intervals across training seeds, sample std ddof=1",
               "warning": "Only three final seeds: CI is uncertain. No CI for n=1. Not a binomial/state-sampling CI.",
               "moves": "conditional on success; null means no success, not zero moves",
               "range_aggregation": "unweighted mean of per-depth success rates; shared final boundary",
               "stage_analysis": "observed changes during subsequent training, not an isolated causal switch effect"})
    print(f"Measured-result report: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    build_report(load_config(args.config), args.allow_missing)


if __name__ == "__main__":
    main()
