"""Inventory and evaluate stored checkpoints. No optimizer/engine is created."""
import argparse
import gc
import gzip
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from cube_env import ACTIONS
from lab.common import ROOT, digest, environment_hash, file_hash, load_config, run_path, source_hash, suite_path
from lab.dqn import QNetwork
from lab.prepare import read_suite, check_suite_config
from diagnostics.common import write_csv, write_json
from diagnostics.qvalues import one_move_table
from .fast_eval import evaluate_cases, metrics


def parameter_hash(state_dict):
    hasher = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        hasher.update(name.encode())
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def inventory(cfg):
    rows, models, missing = [], [], []
    expected = list(range(100000, cfg["total_steps"] + 1, 100000))
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            run = run_path(cfg, method, seed)
            present = set()
            for path in sorted((run / "checkpoints").glob("*.pt")):
                data = torch.load(path, map_location="cpu", weights_only=True)
                if data.get("schema") != "curriculum_dqn_v1":
                    raise ValueError(f"Unknown checkpoint: {path}")
                step = int(data["global_step"])
                if data["config"] != cfg or data["method"] != method or data["seed"] != seed:
                    raise ValueError(f"Checkpoint config/run mismatch: {path}")
                if data["environment_hash"] != environment_hash() or data["actions"] != list(ACTIONS):
                    raise ValueError(f"Environment/action mismatch: {path}")
                if path.stem.startswith("step_") and int(path.stem[5:]) != step:
                    raise ValueError(f"Filename and actual saved step differ: {path}")
                record = {"method": method, "seed": seed, "filename": path.name, "actual_step": step,
                          "checkpoint": str(path), "checkpoint_sha256": file_hash(path),
                          "parameter_sha256": parameter_hash(data["model"]), "config_hash": digest(cfg),
                          "training_source_hash": data["source_hash"], "current_source_matches": data["source_hash"] == source_hash(),
                          "trained_max_depth": data["stage"]["max_depth"],
                          "updates": data["updates"], "replay_size": data["replay"]["size"],
                          "hidden_sizes": str(cfg["hidden_sizes"]), "is_latest_alias": path.name == "latest.pt"}
                rows.append(record)
                if not record["is_latest_alias"]:
                    present.add(step)
                    models.append(record)
                del data
            for step in expected:
                if step not in present:
                    missing.append({"method": method, "seed": seed, "missing_step": step})
    # Verify latest aliases against the saved model of the same actual step.
    for row in rows:
        if row["is_latest_alias"]:
            peers = [r for r in models if r["method"] == row["method"] and r["seed"] == row["seed"]
                     and r["actual_step"] == row["actual_step"]]
            row["matches_archive_parameters"] = bool(peers and peers[0]["parameter_sha256"] == row["parameter_sha256"])
        else:
            row["matches_archive_parameters"] = None
    return rows, sorted(models, key=lambda r: (r["method"], r["seed"], r["actual_step"])), missing


def compare_saved_final(rows, folder, step):
    matches = []
    for path in (folder / "evaluation").glob("test_step_*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["global_step"] == step:
            matches.append(path)
    if not matches:
        return {"available": False}
    if len(matches) != 1:
        raise ValueError("Ambiguous pre-existing final evaluation")
    path = matches[0].parent / "cases.jsonl"
    by_id = {r["id"]: r for r in rows}
    mismatches = []
    fields = ("success", "solution_moves", "actions_taken", "state_revisits", "immediate_inverses", "repeated_actions", "timeout", "actions")
    old_ids = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            old = json.loads(line)
            old_ids.add(old["id"])
            new = by_id.get(old["id"])
            if new is None or any(old[k] != new[k] for k in fields):
                mismatches.append(old["id"])
    return {"available": True, "compared_cases": len(old_ids),
            "mismatch_count": len(mismatches) + len(set(by_id) - old_ids),
            "mismatch_examples": mismatches[:10], "original_summary": str(matches[0])}


def analyse(cfg, out, backend="batch", batch_size=1024, selected_steps=None):
    out = Path(out).resolve()
    if out.exists():
        # Resume only this NEW analysis directory, never an original run directory.
        manifest = json.loads((out / "analysis_manifest.json").read_text(encoding="utf-8"))
        if manifest["config_hash"] != digest(cfg):
            raise ValueError("Analysis config differs")
    else:
        out.mkdir(parents=True, exist_ok=False)
    suite_file = suite_path(cfg, "test")
    suite = read_suite(suite_file)
    check_suite_config(suite, cfg, "test")
    suite_sha = file_hash(suite_file)
    manifest_path = out / "analysis_manifest.json"
    if manifest_path.exists():
        if manifest["suite_sha256"] != suite_sha or manifest["analysis_source_hash"] != analysis_source_hash():
            raise ValueError("Cannot resume analysis with a different suite or implementation")
    else:
        write_json(manifest_path, {"schema": 1, "config_hash": digest(cfg), "config": cfg,
                   "suite_sha256": suite_sha, "suite_path": str(suite_file), "split": "test",
                   "test_use": "post-hoc trajectory diagnosis; NOT checkpoint selection or hyperparameter tuning",
                   "selection_policy": "evaluate predeclared stored step grid, keep 1M as original final endpoint",
                   "analysis_source_hash": analysis_source_hash(), "eval_max_steps": cfg["eval_max_steps"],
                   "main_cases": sum(c["kind"] == "unique_walk" for c in suite["cases"]),
                   "total_cases": len(suite["cases"]), "training_started": False,
                   "backend_requested": backend, "batch_size": batch_size,
                   "floating_point_note": "batch near ties use original scalar greedy; compare all six final action traces against saved scalar evaluation",
                   "torch": str(torch.__version__), "numpy": str(np.__version__)})
    inventory_rows, models, missing = inventory(cfg)
    write_csv(out / "checkpoint_inventory.csv", inventory_rows)
    write_json(out / "missing_checkpoints.json", missing)
    if selected_steps is not None:
        models = [m for m in models if m["actual_step"] in selected_steps]
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"])
    for number, record in enumerate(models, 1):
        tag = f"{record['method']}_seed{record['seed']}_step{record['actual_step']}"
        destination = out / "models" / tag
        if (destination / "summary.json").is_file():
            prior = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
            if prior["checkpoint_sha256"] != record["checkpoint_sha256"] or prior["suite_sha256"] != suite_sha:
                raise ValueError("Existing analysis result differs from checkpoint/suite")
            print(f"Retained {number}/{len(models)} {tag}", flush=True)
            continue
        start = time.perf_counter()
        data = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
        model = QNetwork(cfg["hidden_sizes"])
        model.load_state_dict(data["model"])
        model.eval()
        original_hash = parameter_hash(model.state_dict())
        probes = one_move_table(model, cfg)
        del data
        rows, eval_info = evaluate_cases(model, suite["cases"], cfg["eval_max_steps"], backend, batch_size)
        verification = {"available": False}
        if record["actual_step"] == cfg["total_steps"]:
            verification = compare_saved_final(rows, run_path(cfg, record["method"], record["seed"]), record["actual_step"])
            if verification.get("mismatch_count", 0) and backend != "scalar":
                print(f"Batch/scalar trace difference for {tag}; recomputing this model with canonical scalar cache", flush=True)
                rows, eval_info = evaluate_cases(model, suite["cases"], cfg["eval_max_steps"], "scalar", batch_size)
                verification = compare_saved_final(rows, run_path(cfg, record["method"], record["seed"]), record["actual_step"])
            if verification.get("mismatch_count", 0):
                raise ValueError(f"Final evaluation mismatch persists: {verification}")
        if parameter_hash(model.state_dict()) != original_hash:
            raise AssertionError("Evaluation changed parameters")
        summary = {**record, "suite_sha256": suite_sha, "posthoc_test": True,
                   "eval_max_steps": cfg["eval_max_steps"], "groups": metrics(rows),
                   "evaluation_backend": eval_info, "original_final_verification": verification,
                   "parameter_hash_after": parameter_hash(model.state_dict()),
                   "elapsed_seconds": time.perf_counter() - start}
        destination.mkdir(parents=True, exist_ok=True)
        with gzip.open(destination / "cases.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        np.savez_compressed(destination / "outcomes.npz",
                            ids=np.asarray([r["id"] for r in rows]),
                            success=np.asarray([r["success"] for r in rows], dtype=np.bool_))
        write_csv(destination / "one_move_q.csv", [{**record, **p} for p in probes])
        write_json(destination / "summary.json", summary)
        main = [r for r in summary["groups"] if r["kind"] == "unique_walk"]
        macro = sum(r["success_rate"] for r in main) / len(main)
        print(f"Evaluated {number}/{len(models)} {tag}: macro={macro:.4%}, cache={eval_info['cached_states']}, {summary['elapsed_seconds']:.1f}s", flush=True)
        del model, rows
        gc.collect()
    return out


def analysis_source_hash():
    # Plotting/report additions must not invalidate already measured rollouts.
    folder = Path(__file__).parent
    return digest({name: (folder / name).read_text(encoding="utf-8") for name in ("run.py", "fast_eval.py")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("batch", "scalar"), default="batch")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--steps", type=int, nargs="+")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    analyse(load_config(args.config), args.output, args.backend, args.batch_size, args.steps)


if __name__ == "__main__":
    main()
