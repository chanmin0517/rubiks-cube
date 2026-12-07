import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "no_immediate_inverse_no_identical_triple_v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_hash():
    # Normalise line endings so a Windows/Linux checkout has the same identity.
    return hashlib.sha256((ROOT / "cube_env.py").read_text(encoding="utf-8-sig").encode()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_for(seed, role, depth=0):
    return int(digest([seed, role, depth])[:15], 16)


def load_config(path="configs/base.json"):
    cfg = json.loads(resolve(path).read_text(encoding="utf-8-sig"))
    defaults = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
    if set(cfg) != set(defaults):
        raise ValueError(f"Config keys differ: {set(cfg) ^ set(defaults)}")
    integer_keys = ("total_steps", "max_episode_steps", "replay_capacity", "batch_size",
                    "learning_starts", "train_frequency", "target_update_steps", "epsilon_decay_steps",
                    "checkpoint_every", "log_every", "torch_threads", "eval_cases_per_depth",
                    "eval_max_depth", "exhaustive_state_cap", "reset_attempt_limit")
    for key in integer_keys:
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["exhaustive_max_depth"]) is not int or not 0 <= cfg["exhaustive_max_depth"] <= 5:
        raise ValueError("exhaustive_max_depth must be 0..5; the state cap is also enforced")
    if not cfg["train_max_depths"] or any(type(d) is not int or d not in (2, 3, 4, 5) for d in cfg["train_max_depths"]):
        raise ValueError("train_max_depths must select from 2,3,4,5")
    if len(set(cfg["train_max_depths"])) != len(cfg["train_max_depths"]):
        raise ValueError("Duplicate training depths")
    seeds = cfg["train_seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("train_seeds must contain distinct nonnegative integers")
    if type(cfg["eval_seed"]) is not int or cfg["eval_seed"] < 0 or cfg["eval_seed"] in seeds:
        raise ValueError("Use a separate fixed evaluation seed")
    if not cfg["hidden_sizes"] or any(type(n) is not int or n <= 0 for n in cfg["hidden_sizes"]):
        raise ValueError("Invalid hidden_sizes")
    if cfg["batch_size"] > cfg["replay_capacity"] or cfg["learning_starts"] < cfg["batch_size"]:
        raise ValueError("Require batch_size <= replay_capacity and learning_starts >= batch_size")
    for key in ("learning_rate", "gradient_clip", "gamma", "epsilon_start", "epsilon_end", "success_reward", "step_reward"):
        if not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]):
            raise ValueError(f"{key} must be finite")
    if not 0 <= cfg["epsilon_end"] <= cfg["epsilon_start"] <= 1 or not 0 <= cfg["gamma"] <= 1:
        raise ValueError("Invalid gamma or epsilon bounds")
    if cfg["learning_rate"] <= 0 or cfg["gradient_clip"] <= 0 or cfg["device"] not in ("cpu", "cuda"):
        raise ValueError("Invalid optimizer/device settings")
    if type(cfg["deterministic"]) is not bool:
        raise ValueError("deterministic must be boolean")
    for key in ("experiment", "artifacts_root", "suite_path"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must be nonempty")
    return cfg


def run_path(cfg, depth, seed):
    return resolve(cfg["artifacts_root"]) / "runs" / f"d{depth}" / f"seed{seed}"


def controlled_config_hash(cfg):
    # The full shared config must match across all experimental conditions.
    return digest(cfg)
