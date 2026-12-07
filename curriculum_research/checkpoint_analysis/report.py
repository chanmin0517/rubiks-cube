"""Aggregate actual post-hoc test measurements; never trains/selects a model."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

from lab.common import load_config, suite_path, file_hash, digest
from lab.prepare import read_suite
from diagnostics.common import write_csv, write_json


METRICS = ("success_rate", "mean_solution_moves", "mean_actions", "state_revisit_ratio",
           "immediate_inverse_ratio", "repeat_action_ratio", "timeout_rate")


def stats(values):
    from scipy.stats import t
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean = statistics.mean(values)
    if len(values) == 1:
        return {"n": 1, "mean": mean, "std": None, "ci_low": None, "ci_high": None}
    std = statistics.stdev(values)
    margin = float(t.ppf(.975, len(values) - 1)) * std / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "std": std, "ci_low": mean-margin, "ci_high": mean+margin}


def weighted_overall(groups, maximum):
    groups = [g for g in groups if g["kind"] == "unique_walk"]
    n = sum(g["n_cases"] for g in groups)
    solved = sum(g["successes"] for g in groups)
    action_count = sum(g["mean_actions"] * g["n_cases"] for g in groups)
    pairs = action_count - n
    inside = [g["success_rate"] for g in groups if g["depth"] <= maximum]
    outside = [g["success_rate"] for g in groups if g["depth"] > maximum]
    common_in = [g["success_rate"] for g in groups if g["depth"] <= 10]
    common_ood = [g["success_rate"] for g in groups if g["depth"] > 10]
    return {"n_cases": n, "successes": solved, "macro_success": statistics.mean(g["success_rate"] for g in groups),
            "micro_success": solved/n, "mean_actions": action_count/n,
            "mean_solution_moves": sum((g["mean_solution_moves"] or 0)*g["successes"] for g in groups)/solved if solved else None,
            "state_revisit_ratio": sum(g["state_revisit_ratio"]*g["mean_actions"]*g["n_cases"] for g in groups)/action_count,
            "immediate_inverse_ratio": sum((g["immediate_inverse_ratio"] or 0)*(g["mean_actions"]-1)*g["n_cases"] for g in groups)/pairs if pairs else None,
            "timeout_rate": 1-solved/n, "in_current_range_macro": statistics.mean(inside) if inside else None,
            "out_current_range_macro": statistics.mean(outside) if outside else None,
            "common_in_1_10_macro": statistics.mean(common_in) if common_in else None,
            "common_ood_11_15_macro": statistics.mean(common_ood) if common_ood else None}


def read_results(inputs):
    summaries, directories, inventories, manifests = {}, {}, {}, []
    for source in map(Path, inputs):
        manifest = json.loads((source / "analysis_manifest.json").read_text(encoding="utf-8"))
        manifests.append(manifest)
        with (source / "checkpoint_inventory.csv").open(encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                if r["is_latest_alias"] == "False":
                    inventories[r["method"], int(r["seed"]), int(r["actual_step"])] = r
        for path in source.glob("models/*/summary.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            key = (record["method"], record["seed"], record["actual_step"])
            if key in summaries:
                raise ValueError(f"Duplicate analysis observation: {key}")
            summaries[key] = record
            directories[key] = path.parent
    for field in ("suite_sha256", "config_hash", "analysis_source_hash"):
        if len({m[field] for m in manifests}) != 1:
            raise ValueError(f"Input analyses differ in {field}")
    return summaries, directories, inventories, manifests


def build(inputs, destination, cfg, allow_partial=False):
    results, dirs, inventory, manifests = read_results(inputs)
    if not results:
        raise FileNotFoundError("No measured checkpoint evaluations")
    missing = sorted(set(inventory)-set(results))
    if missing and not allow_partial:
        raise ValueError(f"Evaluation still incomplete: {len(missing)} stored models. Use --allow-partial only for an explicitly partial report.")
    suite_file = suite_path(cfg, "test")
    suite = read_suite(suite_file)
    sha = file_hash(suite_file)
    if {r["suite_sha256"] for r in results.values()} != {sha} or {r["config_hash"] for r in results.values()} != {digest(cfg)}:
        raise ValueError("Evaluation suite/config differs")
    if len({r["training_source_hash"] for r in results.values()}) != 1:
        raise ValueError("Training source differs across measured models")
    out = Path(destination).resolve()
    out.mkdir(parents=True, exist_ok=False)
    per_seed, overall, qrows, outcomes = [], [], [], {}
    expected_ids = np.asarray([c["id"] for c in suite["cases"]])
    depths = np.asarray([c["depth"] for c in suite["cases"]])
    main = np.asarray([c["kind"] == "unique_walk" for c in suite["cases"]])
    for key, report in sorted(results.items()):
        method, seed, step = key
        meta = {"method": method, "seed": seed, "step": step,
                "trained_max_depth": report["trained_max_depth"], "checkpoint": report["checkpoint"],
                "checkpoint_sha256": report["checkpoint_sha256"], "parameter_sha256": report["parameter_sha256"],
                "suite_sha256": sha, "split": "test_posthoc"}
        per_seed.extend({**meta, **g} for g in report["groups"])
        overall.append({**meta, **weighted_overall(report["groups"], report["trained_max_depth"])})
        with np.load(dirs[key] / "outcomes.npz", allow_pickle=False) as stored:
            if not np.array_equal(stored["ids"], expected_ids):
                raise ValueError("Case ids/order changed")
            outcomes[key] = stored["success"].copy()
        with (dirs[key] / "one_move_q.csv").open(encoding="utf-8-sig", newline="") as handle:
            for q in csv.DictReader(handle):
                qrows.append({**meta, "scramble": q["scramble"], "correct_action": q["correct_action"],
                              "greedy_action": q["greedy_action"], "correct_selected": q["correct_selected"] == "True",
                              "q_correct": float(q["q_correct"]), "q_greedy": float(q["q_greedy"]),
                              "q_max": max(float(v) for k, v in q.items() if k.startswith("Q_")),
                              "correct_rank": int(q["correct_rank"]), "exact_correct_return": float(q["exact_one_step_return"]),
                              "q_correct_error": float(q["q_correct"])-float(q["exact_one_step_return"]),
                              "greedy_immediate_reward": cfg["success_reward"] if q["correct_selected"] == "True" else cfg["step_reward"]})
    write_csv(out / "per_seed_depth_metrics.csv", per_seed)
    write_csv(out / "per_seed_overall.csv", overall)
    write_csv(out / "one_move_q_all_checkpoints.csv", qrows)
    aggregate = []
    grouped = defaultdict(list)
    for r in per_seed:
        grouped[r["method"], r["step"], r["kind"], r["depth"]].append(r)
    for (method, step, kind, depth), values in sorted(grouped.items()):
        for metric in METRICS:
            aggregate.append({"method": method, "step": step, "kind": kind, "depth": depth,
                              "metric": metric, "cases_per_seed": values[0]["n_cases"], **stats([r[metric] for r in values])})
    write_csv(out / "mean_std_ci_by_step_depth.csv", aggregate)
    overall_agg = []
    overall_grouped = defaultdict(list)
    for r in overall:
        overall_grouped[r["method"], r["step"]].append(r)
    overall_fields = ("macro_success", "micro_success", "mean_actions", "mean_solution_moves", "state_revisit_ratio",
                      "immediate_inverse_ratio", "timeout_rate", "in_current_range_macro", "out_current_range_macro",
                      "common_in_1_10_macro", "common_ood_11_15_macro")
    for (method, step), values in sorted(overall_grouped.items()):
        for metric in overall_fields:
            overall_agg.append({"method": method, "step": step, "metric": metric, **stats([r[metric] for r in values])})
    write_csv(out / "overall_mean_std_ci.csv", overall_agg)
    # Paired training-seed comparisons use identical checkpoint steps and cases.
    pairs = []
    lookup = {(r["method"], r["seed"], r["step"], r["depth"]): r["success_rate"] for r in per_seed if r["kind"] == "unique_walk"}
    steps = sorted({r["step"] for r in per_seed})
    for step in steps:
        for depth in range(1, cfg["eval_max_depth"]+1):
            differences = [lookup["curriculum", s, step, depth]-lookup["direct", s, step, depth] for s in cfg["train_seeds"]
                           if ("curriculum", s, step, depth) in lookup and ("direct", s, step, depth) in lookup]
            if differences:
                pairs.append({"step": step, "depth": depth, "effect": "curriculum_minus_direct", **stats(differences)})
    write_csv(out / "paired_seed_success_differences.csv", pairs)
    # Exact same-state loss/gain at adjacent curriculum stages, not just net means.
    transitions, boundary = [], 0
    boundaries = []
    for phase in cfg["curriculum_stages"]:
        boundary += phase["steps"]
        boundaries.append((boundary, phase["max_depth"]))
    for seed in cfg["train_seeds"]:
        for (before_step, before_max), (after_step, after_max) in zip(boundaries, boundaries[1:]):
            before = outcomes.get(("curriculum", seed, before_step))
            after = outcomes.get(("curriculum", seed, after_step))
            if before is None or after is None:
                continue
            for depth in range(1, cfg["eval_max_depth"]+1):
                mask = main & (depths == depth)
                a, b = before[mask], after[mask]
                lost = int((a & ~b).sum())
                gained = int((~a & b).sum())
                transitions.append({"seed": seed, "before_step": before_step, "after_step": after_step,
                     "before_max_depth": before_max, "after_max_depth": after_max, "depth": depth,
                     "old_depth": depth <= before_max, "newly_added_depth": before_max < depth <= after_max,
                     "n_cases": len(a), "solved_before": int(a.sum()), "solved_after": int(b.sum()),
                     "lost_previously_solved": lost, "newly_solved": gained,
                     "fraction_of_previously_solved_lost": lost/int(a.sum()) if a.sum() else None,
                     "net_change_pp": 100*(float(b.mean())-float(a.mean()))})
    write_csv(out / "curriculum_same_state_losses_gains.csv", transitions)
    # Peak values are descriptive post-hoc statistics, never selection criteria.
    peak_rows, collapse = [], []
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            for depth in range(1, cfg["eval_max_depth"]+1):
                series = sorted((r for r in per_seed if r["method"]==method and r["seed"]==seed
                                 and r["kind"]=="unique_walk" and r["depth"]==depth), key=lambda r:r["step"])
                if not series:
                    continue
                maximum = max(r["success_rate"] for r in series)
                last = next((r for r in series if r["step"]==cfg["total_steps"]), None)
                prior_peak = -1.
                first_zero = None
                largest_drop = (0., None, None)
                for i, row in enumerate(series):
                    if first_zero is None and row["success_rate"] == 0 and prior_peak > 0:
                        first_zero = (series[i-1]["step"], row["step"])
                    if i:
                        drop = series[i-1]["success_rate"]-row["success_rate"]
                        if drop > largest_drop[0]:
                            largest_drop = (drop, series[i-1]["step"], row["step"])
                    prior_peak = max(prior_peak,row["success_rate"])
                peak_rows.append({"method":method,"seed":seed,"depth":depth,"observed_peak":maximum,
                                  "peak_steps":";".join(str(r["step"]) for r in series if r["success_rate"]==maximum),
                                  "final_success":last["success_rate"] if last else None,
                                  "peak_minus_final_pp":100*(maximum-last["success_rate"]) if last else None})
                collapse.append({"method":method,"seed":seed,"depth":depth,"observed_peak":maximum,
                                 "first_zero_after_positive_from":first_zero[0] if first_zero else None,
                                 "first_zero_after_positive_to":first_zero[1] if first_zero else None,
                                 "largest_drop_from":largest_drop[1],"largest_drop_to":largest_drop[2],
                                 "largest_adjacent_drop_pp":100*largest_drop[0]})
    write_csv(out / "observed_peaks_and_final_gaps.csv", peak_rows)
    write_csv(out / "collapse_intervals.csv", collapse)
    # Reference-stage retention is less hindsight-sensitive than peak retention.
    retention = []
    for seed in cfg["train_seeds"]:
        for depth in range(1,cfg["direct_max_depth"]+1):
            reference = next(((s,d) for s,d in boundaries if d>=depth),None)
            if not reference:
                continue
            a=lookup.get(("curriculum",seed,reference[0],depth))
            b=lookup.get(("curriculum",seed,cfg["total_steps"],depth))
            if a is not None and b is not None:
                retention.append({"seed":seed,"depth":depth,"reference_step":reference[0],
                                  "reference_success":a,"final_success":b,"delta_pp":100*(b-a)})
    write_csv(out / "retention_first_covering_stage_to_final.csv", retention)
    # A discrete grid summary is NOT continuous AUC or an interpolated curve.
    stability = []
    for method in ("direct","curriculum"):
        for seed in cfg["train_seeds"]:
            series=sorted((r for r in overall if r["method"]==method and r["seed"]==seed),key=lambda r:r["step"])
            values=[r["macro_success"] for r in series]
            if values:
                stability.append({"method":method,"seed":seed,"observed_checkpoints":len(values),
                                  "mean_on_observed_grid":statistics.mean(values),
                                  "sample_std_across_steps":statistics.stdev(values) if len(values)>1 else None,
                                  "mean_absolute_step_change":statistics.mean(abs(b-a) for a,b in zip(values,values[1:])) if len(values)>1 else None,
                                  "largest_adjacent_macro_drop_pp":100*max([0]+[a-b for a,b in zip(values,values[1:])])})
    write_csv(out / "stability_observed_grid.csv",stability)
    make_figures(out,cfg,aggregate,overall_agg,retention,qrows,overall,boundaries,sha)
    final_checks=[{"method":r["method"],"seed":r["seed"],**r["original_final_verification"]}
                  for r in results.values() if r["actual_step"]==cfg["total_steps"]]
    write_json(out / "report_provenance.json",{
        "config":cfg,"suite_sha256":sha,"suite_path":str(suite_file),"split":"test_posthoc",
        "measured_models":len(results),"missing_model_evaluations":missing,
        "stored_checkpoint_inventory_models":len(inventory),"original_final_trace_checks":final_checks,
        "selection_rule":"No model chosen on test results; original final remains 1M. Peaks are descriptive only.",
        "uncertainty":"mean/sample std/95% t CI across 3 training seeds; not independent state draws; small n",
        "plots":"measured checkpoint grid only; no invented observations, missing cells masked; marker connectors only visual guides",
        "macro":"equal weight per walk-depth rate; micro weights actual case counts; BFS not pooled",
        "collapse":"intervals refer to available 100k-step snapshots, not exact onset time or causation",
        "q_error":"only Q(correct immediate terminal action)-1 is a known value error; wrong action Q is not compared to its immediate reward as a value error",
        "training_performed":False})
    print(f"Report complete: {out}; {len(results)} measured models, missing={len(missing)}",flush=True)
    return out


def make_figures(out,cfg,aggregate,overall_agg,retention,qrows,overall,boundaries,sha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":13})
    footer=f"POST-HOC TEST | suite {sha[:12]} | Greedy, 100 actions | 3 training seeds | measured checkpoints only"
    colors={"direct":"#2878b5","curriculum":"#ee7733"}
    def save(fig,name):
        fig.text(.5,.015,footer,ha="center",fontsize=9)
        fig.tight_layout(rect=[0,.045,1,.96])
        fig.savefig(out/f"{name}.png",dpi=180,facecolor="white")
        plt.close(fig)
    def heatmap(method,stage_only,name):
        rows=[r for r in aggregate if r["method"]==method and r["kind"]=="unique_walk" and r["metric"]=="success_rate"]
        steps=sorted({r["step"] for r in rows if not stage_only or r["step"] in {s for s,d in boundaries}})
        grid=np.full((cfg["eval_max_depth"],len(steps)),np.nan)
        for row in rows:
            if row["step"] in steps:
                grid[row["depth"]-1,steps.index(row["step"])]=100*row["mean"]
        fig,ax=plt.subplots(figsize=(13.33,7.5))
        cmap=plt.get_cmap("viridis").copy();cmap.set_bad("#dddddd")
        im=ax.imshow(grid,aspect="auto",interpolation="nearest",vmin=0,vmax=100,cmap=cmap)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i,j]):
                    text=f"{grid[i,j]:.2f}" if 0<grid[i,j]<1 else f"{grid[i,j]:.1f}"
                    ax.text(j,i,text,ha="center",va="center",fontsize=9,color="black" if grid[i,j]>55 else "white")
        ax.set(xticks=range(len(steps)),xticklabels=[f"{s/1e6:.1f}M" for s in steps],
               yticks=range(cfg["eval_max_depth"]),yticklabels=range(1,cfg["eval_max_depth"]+1),
               xlabel="Training environment steps",ylabel="Scramble walk length",title=f"{method.title()}: success rate (%)")
        fig.colorbar(im,ax=ax,label="Success (%)")
        save(fig,name)
    heatmap("direct",False,"01_direct_depth_step_success")
    heatmap("curriculum",True,"02_curriculum_stage_depth_success")
    fig,axes=plt.subplots(2,2,figsize=(13.33,7.5))
    for ax,metric,title in zip(axes.flat,("macro_success","common_in_1_10_macro","common_ood_11_15_macro","micro_success"),
                              ("All depths: equal-depth macro","Common depths 1-10","Common out-of-range depths 11-15","All cases: micro success")):
        for method in colors:
            rows=sorted((r for r in overall_agg if r["method"]==method and r["metric"]==metric),key=lambda r:r["step"])
            x=[r["step"]/1e6 for r in rows];y=[100*r["mean"] for r in rows]
            err=[100*(r["ci_high"]-r["mean"]) if r["ci_high"] is not None else 0 for r in rows]
            ax.errorbar(x,y,yerr=err,fmt="o",capsize=3,label=method,color=colors[method])
        ax.set(title=title,xlabel="Training steps (millions)",ylabel="Success (%)",ylim=(0,100))
        ax.grid(alpha=.2)
    axes[0,0].legend();save(fig,"03_direct_vs_curriculum_process")
    # Curves for all individual evaluation depths: dots are actual observations.
    for method in colors:
        fig,axes=plt.subplots(5,3,figsize=(13.33,10))
        for depth,ax in enumerate(axes.flat,1):
            observations=[r for r in aggregate if r["method"]==method and r["kind"]=="unique_walk"
                          and r["depth"]==depth and r["metric"]=="success_rate"]
            observations=sorted(observations,key=lambda r:r["step"])
            ax.plot([r["step"]/1e6 for r in observations],[100*r["mean"] for r in observations],"o",color=colors[method])
            ax.set(title=f"Depth {depth}",ylim=(0,100));ax.grid(alpha=.2)
        fig.suptitle(f"{method.title()}: depth-wise mean success at measured checkpoints")
        save(fig,f"{method}_all_depth_trajectories")
    fig,ax=plt.subplots(figsize=(13.33,7.5))
    steps=[s for s,d in boundaries];grid=np.full((cfg["direct_max_depth"],len(steps)),np.nan)
    for depth in range(1,cfg["direct_max_depth"]+1):
        refstep=next(s for s,d in boundaries if d>=depth)
        for j,step in enumerate(steps):
            if step<refstep:continue
            now=[r["mean"] for r in aggregate if r["method"]=="curriculum" and r["kind"]=="unique_walk" and r["depth"]==depth and r["step"]==step and r["metric"]=="success_rate"]
            ref=[r["mean"] for r in aggregate if r["method"]=="curriculum" and r["kind"]=="unique_walk" and r["depth"]==depth and r["step"]==refstep and r["metric"]=="success_rate"]
            if now and ref:grid[depth-1,j]=100*(now[0]-ref[0])
    maxabs=max(1,float(np.nanmax(np.abs(grid))))
    cmap=plt.get_cmap("RdBu").copy();cmap.set_bad("#dddddd")
    im=ax.imshow(grid,aspect="auto",interpolation="nearest",cmap=cmap,norm=TwoSlopeNorm(vmin=-maxabs,vcenter=0,vmax=maxabs))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i,j]):ax.text(j,i,f"{grid[i,j]:+.1f}",ha="center",va="center")
    ax.set(xticks=range(len(steps)),xticklabels=[f"{s/1e6:.1f}M" for s in steps],yticks=range(cfg["direct_max_depth"]),
           yticklabels=range(1,cfg["direct_max_depth"]+1),xlabel="Curriculum checkpoint",ylabel="Evaluation walk depth",
           title="Retention: change from first stage covering that depth (pp)")
    fig.colorbar(im,ax=ax,label="Change (pp), negative = loss");save(fig,"04_curriculum_retention")
    fig,axes=plt.subplots(1,2,figsize=(13.33,7.5),sharey=True)
    for method,ax in zip(("direct","curriculum"),axes):
        for step,maximum in boundaries:
            rows=sorted((r for r in aggregate if r["method"]==method and r["step"]==step and r["kind"]=="unique_walk" and r["metric"]=="success_rate"),key=lambda r:r["depth"])
            ax.plot([r["depth"] for r in rows],[100*r["mean"] for r in rows],"o-",label=f"{step/1e6:.1f}M")
        ax.axvline(10.5,color="grey",linestyle=":")
        ax.set(title=method,xlabel="Scramble walk length",ylabel="Success (%)",ylim=(0,100));ax.legend(fontsize=9)
    save(fig,"05_generalization_by_checkpoint")
    fig,ax=plt.subplots(figsize=(13.33,7.5))
    upper=.2
    for method in colors:
        rows=sorted((r for r in overall_agg if r["method"]==method and r["metric"]=="common_ood_11_15_macro"),key=lambda r:r["step"])
        y=[100*r["mean"] for r in rows]
        err=[100*(r["ci_high"]-r["mean"]) if r["ci_high"] is not None else 0 for r in rows]
        ax.errorbar([r["step"]/1e6 for r in rows],y,yerr=err,fmt="o",capsize=3,label=method,color=colors[method])
        upper=max([upper]+[a+b for a,b in zip(y,err)])
    ax.set(xlabel="Training steps (millions)",ylabel="Success (%) - zoomed scale",ylim=(0,upper*1.1),
           title="Common out-of-training range: depths 11-15 (small absolute success rates)")
    ax.legend();ax.grid(alpha=.2);save(fig,"common_ood_zoom")
    fig,axes=plt.subplots(len(cfg["train_seeds"]),2,figsize=(13.33,9),squeeze=False)
    for i,seed in enumerate(cfg["train_seeds"]):
        entries=defaultdict(list)
        for r in qrows:
            if r["method"]=="direct" and r["seed"]==seed:entries[r["step"]].append(r)
        x=sorted(entries)
        axes[i,0].plot([s/1e6 for s in x],[statistics.mean(r["q_correct"] for r in entries[s]) for s in x],"o-",label="Q(correct)")
        axes[i,0].plot([s/1e6 for s in x],[statistics.mean(r["q_max"] for r in entries[s]) for s in x],"s-",label="Max Q")
        axes[i,0].axhline(1,color="grey",linestyle="--",label="Exact terminal return 1")
        axes[i,0].set(title=f"Direct seed {seed}: 12 one-turn states",ylabel="Mean Q")
        axes[i,0].legend(fontsize=9)
        axes[i,1].plot([s/1e6 for s in x],[statistics.mean(r["correct_rank"] for r in entries[s]) for s in x],"o-",color=colors["direct"])
        axes[i,1].set(title="Correct inverse action rank",ylabel="Mean rank (1 is best)",ylim=(12.5,.5))
    for ax in axes[-1]:ax.set_xlabel("Training steps (millions)")
    save(fig,"06_direct_q_and_rank")
    fig,axes=plt.subplots(1,2,figsize=(13.33,7.5))
    for j,step in enumerate((400000,cfg["total_steps"])):
        ax=axes[j]
        for seed in cfg["train_seeds"]:
            vals=[]
            for method in ("direct","curriculum"):
                value=next((r["macro_success"] for r in overall if r["method"]==method and r["seed"]==seed and r["step"]==step),None)
                vals.append(np.nan if value is None else 100*value)
            ax.plot([0,1],vals,"o-",label=f"seed {seed}")
        ax.set(xticks=[0,1],xticklabels=["Direct","Curriculum"],ylabel="Equal-depth macro success (%)",title=f"Paired training seeds at {step/1e6:.1f}M",ylim=(0,100));ax.legend()
    save(fig,"07_paired_seed_results")
    fig,axes=plt.subplots(1,2,figsize=(13.33,7.5))
    for method in colors:
        for ax,metric,title in zip(axes,("state_revisit_ratio","immediate_inverse_ratio"),("State revisit / all actions","Immediate inverses / adjacent action pairs")):
            rows=sorted((r for r in overall_agg if r["method"]==method and r["metric"]==metric),key=lambda r:r["step"])
            ax.plot([r["step"]/1e6 for r in rows],[100*r["mean"] for r in rows],"o-",label=method,color=colors[method])
            ax.set(title=title,xlabel="Training steps (millions)",ylabel="Ratio (%)",ylim=(0,100));ax.legend()
    save(fig,"08_repetition_ratios")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",nargs="+",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    build(args.inputs,args.output,load_config(args.config),args.allow_partial)


if __name__=="__main__":main()
