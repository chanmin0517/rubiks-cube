"""Tables and figures from actual completed evaluations only; no demo scores."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict

from .common import load_config, resolve, write_json


def mean_ci(values, confidence=.95):
    """Student t interval across independent TRAINING-SEED means."""
    from scipy.stats import t
    values = [float(v) for v in values if v is not None]
    n = len(values)
    if not n:
        return {"n_seeds": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean = statistics.mean(values)
    if n == 1:
        return {"n_seeds": 1, "mean": mean, "ci_low": None, "ci_high": None}
    margin = float(t.ppf((1 + confidence) / 2, n - 1)) * statistics.stdev(values) / math.sqrt(n)
    return {"n_seeds": n, "mean": mean, "ci_low": mean - margin, "ci_high": mean + margin}


METRICS = ("success_rate", "mean_solution_steps", "mean_steps_taken",
           "mean_repeat_action_count", "mean_immediate_inverse_count", "mean_state_revisit_count")


def aggregate(reports):
    groups = defaultdict(list)
    for report in reports:
        for row in report["groups"]:
            groups[(report["max_train_depth"], row["kind"], row["depth"])].append(row)
    result = []
    for (maximum, kind, depth), rows in sorted(groups.items()):
        if len({r["n"] for r in rows}) != 1:
            raise ValueError("Case counts differ across seeds")
        for metric in METRICS:
            result.append({"max_train_depth": maximum, "kind": kind, "eval_depth": depth,
                           "metric": metric, "cases_per_seed": rows[0]["n"],
                           "out_of_training_depth_range": depth > maximum,
                           **mean_ci([r[metric] for r in rows])})
    return result


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_report(cfg, allow_missing=False):
    root = resolve(cfg["artifacts_root"])
    paths = sorted(root.glob("runs/d*/seed*/evaluations/*/summary.json"))
    reports = []
    keys = set()
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["train_step"] != report["budget"]:
            continue  # Never compare unfinished budgets against completed runs.
        key = (report["max_train_depth"], report["seed"])
        if key in keys:
            raise ValueError(f"Duplicate completed evaluation for {key}")
        keys.add(key)
        reports.append(report)
    if not reports:
        raise FileNotFoundError("No completed evaluation results. No tables/figures were fabricated.")
    expected = {(d, s) for d in cfg["train_max_depths"] for s in cfg["train_seeds"]}
    missing = sorted(expected - keys)
    if keys - expected:
        raise ValueError("Unexpected conditions outside this config")
    if missing and not allow_missing:
        raise ValueError(f"Missing completed runs: {missing}; use --allow-missing for explicitly partial reporting")
    from .common import controlled_config_hash
    if {r["config_hash"] for r in reports} != {controlled_config_hash(cfg)}:
        raise ValueError("Shared configs/hyperparameters do not match")
    for field in ("suite_sha256", "environment_hash", "training_source_hash", "train_step"):
        if len({r[field] for r in reports}) != 1:
            raise ValueError(f"Incomparable reports: different {field}")
    rows = aggregate(reports)
    destination = root / "reports" / reports[0]["suite_sha256"][:12]
    destination.mkdir(parents=True, exist_ok=True)
    save_csv(destination / "comparison.csv", rows)
    seed_rows = []
    for report in reports:
        for group in report["groups"]:
            seed_rows.append({"max_train_depth": report["max_train_depth"], "seed": report["seed"], **group})
    save_csv(destination / "per_seed.csv", seed_rows)
    # Equal evaluation depth is the primary comparison. A shared OOD macro uses
    # only depths above the LARGEST training maximum (default: 6,7,8).
    common_ood_depths = list(range(max(cfg["train_max_depths"]) + 1, cfg["eval_max_depth"] + 1))
    ood_by_condition = defaultdict(list)
    for report in reports:
        values = [r["success_rate"] for r in report["groups"]
                  if r["kind"] == "sampled" and r["depth"] in common_ood_depths]
        if len(values) == len(common_ood_depths) and values:
            ood_by_condition[report["max_train_depth"]].append(statistics.mean(values))
    ood = [{"max_train_depth": d, "eval_depths": ",".join(map(str, common_ood_depths)),
            **mean_ci(values)} for d, values in sorted(ood_by_condition.items())]
    save_csv(destination / "common_ood.csv", ood)
    # Paired seed-label differences (same evaluation suite), baseline smallest D.
    lookup = {(r["max_train_depth"], r["seed"], g["kind"], g["depth"]): g["success_rate"]
              for r in reports for g in r["groups"]}
    paired = []
    baseline = min(cfg["train_max_depths"])
    categories = sorted({(g["kind"], g["depth"]) for r in reports for g in r["groups"]})
    for maximum in cfg["train_max_depths"]:
        if maximum == baseline:
            continue
        for kind, depth in categories:
            differences = [lookup[(maximum, s, kind, depth)] - lookup[(baseline, s, kind, depth)]
                           for s in cfg["train_seeds"]
                           if (maximum, s, kind, depth) in lookup and (baseline, s, kind, depth) in lookup]
            if differences:
                paired.append({"baseline_depth": baseline, "comparison_depth": maximum,
                               "kind": kind, "eval_depth": depth, **mean_ci(differences)})
    save_csv(destination / "paired_differences.csv", paired)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for kind in ("sampled", "exhaustive"):
        for metric, ylabel in (("success_rate", "Success rate"),
                               ("mean_solution_steps", "Moves on successful episodes"),
                               ("mean_state_revisit_count", "Mean state revisits")):
            fig, ax = plt.subplots(figsize=(8, 5))
            plotted = False
            for maximum in cfg["train_max_depths"]:
                subset = sorted((r for r in rows if r["kind"] == kind and r["metric"] == metric
                                 and r["max_train_depth"] == maximum and r["mean"] is not None),
                                key=lambda r: r["eval_depth"])
                if not subset:
                    continue
                plotted = True
                x = [r["eval_depth"] for r in subset]
                y = [r["mean"] for r in subset]
                line, = ax.plot(x, y, "o-", label=f"Train max {maximum}")
                band = [r for r in subset if r["ci_low"] is not None]
                if band:
                    ax.fill_between([r["eval_depth"] for r in band], [r["ci_low"] for r in band],
                                    [r["ci_high"] for r in band], color=line.get_color(), alpha=.12)
            if plotted:
                ax.set(xlabel="Scramble walk length" if kind == "sampled" else "Exact shortest QTM distance",
                       ylabel=ylabel, title=f"{kind}: mean and 95% t CI across training seeds")
                if metric == "success_rate":
                    ax.set_ylim(0, 1.02)
                ax.grid(alpha=.25)
                ax.legend()
                fig.tight_layout()
                fig.savefig(destination / f"{kind}_{metric}.png", dpi=180)
                fig.savefig(destination / f"{kind}_{metric}.pdf")
            plt.close(fig)
    write_json(destination / "report_metadata.json", {
        "missing_conditions": missing, "suite_sha256": reports[0]["suite_sha256"],
        "ci": "95% Student t confidence interval across training-seed means; not a binomial/state-sampling CI",
        "n1": "CI unavailable for one training seed", "conditional_moves": "only seeds with at least one success contribute",
        "warning": "sampled walk depth above training max is not proof of unseen states or exact distance",
        "common_ood_depths": common_ood_depths,
    })
    print(f"Actual-result report written to {destination}; missing conditions={len(missing)}")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    build_report(load_config(args.config), args.allow_missing)


if __name__ == "__main__":
    main()
