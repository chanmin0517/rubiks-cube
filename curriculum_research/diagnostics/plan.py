"""Create isolated configs only; never starts training or modifies base YAML."""
import argparse
import copy
from pathlib import Path
import yaml
from lab.common import ROOT, load_config, validate
from .common import fresh_output, write_json


def configs(cfg):
    direct4 = copy.deepcopy(cfg)
    direct4.update(experiment="direct4_matched_diagnostic_v1", experiments_root="experiments_direct4_matched",
                   direct_max_depth=4, curriculum_stages=[{"max_depth": 4, "steps": cfg["total_steps"]}])
    slow = copy.deepcopy(cfg)
    slow.update(experiment="direct10_slow_epsilon_diagnostic_v1", experiments_root="experiments_direct10_slow_epsilon",
                epsilon_decay_steps=cfg["total_steps"])
    return {"direct4_current.yaml": validate(direct4), "direct10_slow_epsilon.yaml": validate(slow)}


def old_comparison(cfg, old_root=None):
    old_root = Path(old_root) if old_root else ROOT.parent / "rubiks_research"
    import json
    old_path = old_root / "configs/base.json"
    if not old_path.is_file():
        return {"old_config_available": False}
    old = json.loads(old_path.read_text(encoding="utf-8-sig"))
    return {"old_config_available": True,
            "rows": [{"item": key, "old": old.get(key), "current": cfg.get(key)}
                     for key in ("total_steps", "batch_size", "replay_capacity", "hidden_sizes", "learning_rate",
                                 "gamma", "learning_starts", "train_frequency", "target_update_steps", "epsilon_decay_steps",
                                 "max_episode_steps", "train_seeds", "eval_cases_per_depth", "eval_seed")],
            "old_model_run": "d4/seed11; configured comparison seeds were not all executed",
            "old_training_range": "uniform 1..4 fixed; no warm-start",
            "current_direct_range": "uniform 1..10 fixed; no warm-start",
            "old_evaluation_limit": old["max_episode_steps"], "current_evaluation_limit": cfg["eval_max_steps"],
            "old_evaluation_sampling": "walk distribution with replacement",
            "current_evaluation_sampling": "unique states within each depth",
            "old_cube_source_equals_current": (old_root / "cube_env.py").read_text(encoding="utf-8-sig") == (ROOT / "cube_env.py").read_text(encoding="utf-8-sig")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = fresh_output(args.output, "plans")
    for name, value in configs(cfg).items():
        (out / name).write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    write_json(out / "old_vs_current.json", old_comparison(cfg))
    print(f"Config files only, no training started: {out}")


if __name__ == "__main__":
    main()
