import csv
import hashlib
import json
import math
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "no_immediate_inverse_no_identical_triple_v1"


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def digest(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_hash():
    return digest((ROOT / "cube_env.py").read_text(encoding="utf-8-sig"))


def source_hash():
    return digest({str(p.relative_to(ROOT)): p.read_text(encoding="utf-8-sig")
                   for p in sorted((ROOT / "lab").glob("*.py"))})


def seed_for(seed, role):
    return int(digest([seed, role])[:15], 16)


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(cfg):
    for key, supported in (("optimizer", "adam"), ("loss_function", "smooth_l1"),
                           ("replay_policy", "retain"), ("epsilon_schedule", "global_linear")):
        if cfg[key] != supported:
            raise ValueError(f"This basic DQN supports {key}={supported} only")
    positive_keys = ("total_steps", "direct_max_depth", "batch_size", "replay_capacity", "learning_starts",
                     "train_frequency", "target_update_steps", "epsilon_decay_steps", "max_episode_steps",
                     "eval_max_steps", "torch_threads", "reset_attempt_limit", "log_every", "checkpoint_every",
                     "evaluation_every", "eval_max_depth", "eval_cases_per_depth", "development_cases_per_depth",
                     "walk_enumeration_cap", "unique_draw_attempts", "exhaustive_state_cap")
    for key in positive_keys:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["learning_starts"] < cfg["batch_size"] or cfg["replay_capacity"] < cfg["batch_size"]:
        raise ValueError("Warm-up/capacity must cover one batch")
    if type(cfg["train_seeds"]) is not list or not cfg["train_seeds"]:
        raise ValueError("train_seeds must be nonempty")
    seeds = cfg["train_seeds"]
    if any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct nonnegative integers")
    for key in ("eval_seed", "development_seed"):
        if type(cfg[key]) is not int or cfg[key] < 0 or cfg[key] in seeds:
            raise ValueError("Use independent evaluation seeds")
    if cfg["eval_seed"] == cfg["development_seed"]:
        raise ValueError("Development and final test seeds must differ")
    stages = cfg["curriculum_stages"]
    if not stages or any(set(s) != {"max_depth", "steps"} or
                         any(type(s[k]) is not int or s[k] <= 0 for k in s) for s in stages):
        raise ValueError("Invalid curriculum stages")
    if sum(s["steps"] for s in stages) != cfg["total_steps"]:
        raise ValueError("Curriculum and Direct must have the same total environment-step budget")
    depths = [s["max_depth"] for s in stages]
    if depths != sorted(set(depths)) or depths[-1] != cfg["direct_max_depth"]:
        raise ValueError("Curriculum depths must increase to Direct's final maximum")
    if cfg["eval_max_depth"] <= cfg["direct_max_depth"]:
        raise ValueError("Evaluation must include out-of-training depths")
    for key in ("enumerate_walk_depth", "exhaustive_max_depth"):
        if type(cfg[key]) is not int or not 0 <= cfg[key] <= 5:
            raise ValueError(f"{key} must be 0..5; enumeration caps are enforced")
    if not cfg["hidden_sizes"] or any(type(n) is not int or n <= 0 for n in cfg["hidden_sizes"]):
        raise ValueError("Invalid hidden_sizes")
    for key in ("learning_rate", "gamma", "gradient_clip", "epsilon_start", "epsilon_end", "success_reward", "step_reward"):
        if not isinstance(cfg[key], (float, int)) or not math.isfinite(cfg[key]):
            raise ValueError(f"Invalid {key}")
    if not 0 <= cfg["epsilon_end"] <= cfg["epsilon_start"] <= 1 or not 0 <= cfg["gamma"] <= 1:
        raise ValueError("Invalid epsilon/gamma")
    if cfg["learning_rate"] <= 0 or cfg["gradient_clip"] <= 0 or cfg["device"] not in ("cpu", "cuda"):
        raise ValueError("Invalid optimizer/device")
    for key in ("deterministic", "evaluate_initial"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("experiment", "experiments_root"):
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"Invalid {key}")
    return cfg


def load_config(path="config.yaml"):
    cfg = yaml.safe_load(resolve(path).read_text(encoding="utf-8-sig"))
    expected = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) != set(expected):
        raise ValueError("Config must explicitly contain all documented keys")
    return validate(cfg)


def run_path(cfg, method, seed):
    if method not in ("direct", "curriculum") or seed not in cfg["train_seeds"]:
        raise ValueError("Unknown method or training seed")
    return resolve(cfg["experiments_root"]) / method / f"seed_{seed}"


def suite_path(cfg, split):
    return resolve(cfg["experiments_root"]) / "evaluation/fixed_eval_states" / f"{split}.json"
