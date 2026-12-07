"""Analyse existing identical DEVELOPMENT probes; optionally PRINT full test commands."""
import argparse
import statistics
from collections import defaultdict
from pathlib import Path
from lab.common import load_config, run_path
from .common import fresh_output, read_json, write_csv, write_json


def boundary_steps(cfg):
    result, total = [], 0
    for stage in cfg["curriculum_stages"]:
        total += stage["steps"]
        result.append((total, stage["max_depth"]))
    return result


def full_test_commands(cfg, output_root="diagnostic_runs/full_stage_test"):
    """Does not execute: 15 full evaluations can be expensive."""
    lines = []
    for seed in cfg["train_seeds"]:
        for step, depth in boundary_steps(cfg):
            checkpoint = run_path(cfg, "curriculum", seed) / "checkpoints" / f"step_{step}.pt"
            destination = Path(output_root) / f"seed_{seed}_step_{step}"
            lines.append(f'python -m lab.evaluate --checkpoint "{checkpoint}" --allow-partial --output "{destination}"')
    return lines


def analyse(cfg, output=None):
    out = fresh_output(output, "stages")
    reports, records = [], []
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            folder = run_path(cfg, method, seed)
            for path in (folder / "development").glob("step_*.json"):
                report = read_json(path)
                if report["split"] != "development" or report["method"] != method or report["seed"] != seed:
                    raise ValueError("Development metadata mismatch")
                reports.append(report)
                for group in report["groups"]:
                    if group["kind"] == "unique_walk":
                        records.append({"method": method, "seed": seed, "step": report["global_step"],
                                        "trained_max_depth": report["trained_max_depth"], "depth": group["depth"],
                                        "success_rate": group["success_rate"], "n": group["n"]})
    if not records:
        raise FileNotFoundError("No saved development evaluations")
    for field in ("suite_sha256", "config_hash", "environment_hash", "training_source_hash"):
        if len({r[field] for r in reports}) != 1:
            raise ValueError(f"Development comparisons differ in {field}")
    lookup = {(r["method"], r["seed"], r["step"], r["depth"]): r for r in records}
    counts = defaultdict(set)
    for row in records:
        counts[row["depth"]].add(row["n"])
    if any(len(v) != 1 for v in counts.values()):
        raise ValueError("Different evaluation case counts")
    boundaries = boundary_steps(cfg)
    stages = [r for r in records if r["method"] == "curriculum" and r["step"] in {s for s, d in boundaries}]
    retention = []
    for seed in cfg["train_seeds"]:
        for depth in range(1, cfg["direct_max_depth"] + 1):
            reference = next(((s, d) for s, d in boundaries if d >= depth), None)
            if reference is None:
                continue
            ref = lookup.get(("curriculum", seed, reference[0], depth))
            final = lookup.get(("curriculum", seed, cfg["total_steps"], depth))
            if ref and final:
                retention.append({"seed": seed, "depth": depth, "reference_step": reference[0],
                                  "reference_max_depth": reference[1], "reference_success": ref["success_rate"],
                                  "final_success": final["success_rate"],
                                  "delta_percentage_points": 100 * (final["success_rate"] - ref["success_rate"]),
                                  "n_states": ref["n"]})
    aggregate = []
    for step, maximum in boundaries:
        for depth in range(1, cfg["eval_max_depth"] + 1):
            values = [r["success_rate"] for r in stages if r["step"] == step and r["depth"] == depth]
            if values:
                aggregate.append({"step": step, "trained_max_depth": maximum, "eval_depth": depth,
                                  "n_seeds": len(values), "mean_success": statistics.mean(values)})
    write_csv(out / "development_all_depths.csv", sorted(records, key=lambda r: (r["method"], r["seed"], r["step"], r["depth"])))
    write_csv(out / "curriculum_stages.csv", aggregate)
    write_csv(out / "retention_per_seed.csv", retention)
    (out / "full_test_stage_commands.ps1").write_text("\n".join(full_test_commands(cfg)) + "\n", encoding="utf-8")
    write_json(out / "notes.json", {"suite_sha256": reports[0]["suite_sha256"],
               "scope": "existing DEVELOPMENT data; same fixed cases, no new policy evaluation",
               "full_final_test_not_run": True,
               "forgetting": "negative retained-skill delta is evidence of performance loss, not identification of a unique causal mechanism",
               "reference": "end of the first curriculum stage that includes this depth; not a hindsight best checkpoint"})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for depth in (1, 4):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method, color in (("direct", "tab:blue"), ("curriculum", "tab:orange")):
            by_step = defaultdict(list)
            for seed in cfg["train_seeds"]:
                series = sorted((r for r in records if r["method"] == method and r["seed"] == seed and r["depth"] == depth), key=lambda r: r["step"])
                ax.plot([r["step"] for r in series], [r["success_rate"] for r in series], color=color, alpha=.25)
                for row in series:
                    by_step[row["step"]].append(row["success_rate"])
            x = sorted(by_step)
            ax.plot(x, [statistics.mean(by_step[s]) for s in x], "o-", color=color, label=method)
        for step, maximum in boundaries[:-1]:
            ax.axvline(step, color="grey", alpha=.3, linestyle=":")
        ax.set(xlabel="Training environment steps", ylabel=f"Depth {depth} development success", ylim=(0, 1.03))
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"development_depth_{depth}.png", dpi=170)
        plt.close(fig)
    for row in aggregate:
        if row["eval_depth"] == 4:
            print(f"step={row['step']} max_depth={row['trained_max_depth']} depth4={row['mean_success']:.4%}")
    print(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    parser.add_argument("--print-commands", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.print_commands:
        print("\n".join(full_test_commands(cfg)))
    else:
        analyse(cfg, args.output)


if __name__ == "__main__":
    main()
