"""One-step training engine. Stage changes never reinitialize learning state."""
import os
import random
from pathlib import Path
import torch
from cube_env import ACTIONS
from .common import digest, environment_hash, source_hash, seed_for
from .dqn import QNetwork, ReplayBuffer, epsilon_at, greedy, update
from .environment import ResearchEnv, new_episode
from .schedule import phase_at, trained_phase


def atomic_checkpoint(path, payload, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class Engine:
    def __init__(self, cfg, method, seed):
        if method not in ("direct", "curriculum") or seed not in cfg["train_seeds"]:
            raise ValueError("Unknown method/seed")
        if cfg["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.cfg, self.method, self.seed = dict(cfg), method, seed
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(cfg["torch_threads"])
        torch.use_deterministic_algorithms(cfg["deterministic"])
        torch.backends.cudnn.benchmark = False
        # Paired seed design: fresh models with equal random initialization
        # across Direct/Curriculum, WITHOUT loading either method's weights.
        self.initial_seed = seed_for(seed, "paired_network_initialization")
        torch.manual_seed(self.initial_seed)
        self.model = QNetwork(cfg["hidden_sizes"]).to(cfg["device"])
        self.target = QNetwork(cfg["hidden_sizes"]).to(cfg["device"])
        self.target.load_state_dict(self.model.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])
        self.replay = ReplayBuffer(cfg["replay_capacity"], seed_for(seed, "replay"))
        self.depth_rng = random.Random(seed_for(seed, "depth"))
        self.scramble_rng = random.Random(seed_for(seed, "scramble"))
        self.action_rng = random.Random(seed_for(seed, "exploration"))
        self.env = ResearchEnv(cfg)
        self.global_step = self.updates = self.episodes = 0
        self.current = self.obs = None
        self.episode_return = 0.
        self.rejected_starts = 0
        self.last_metrics = {"td_loss": None, "mean_q": None}

    @property
    def phase(self):
        return phase_at(self.global_step, self.method, self.cfg)

    @property
    def learned_phase(self):
        return trained_phase(self.global_step, self.method, self.cfg)

    def one_step(self):
        if self.global_step >= self.cfg["total_steps"]:
            raise StopIteration("Budget exhausted")
        phase = self.phase
        if self.current is None:
            depth = self.depth_rng.randint(1, phase["max_depth"])
            self.obs, self.current, rejected = new_episode(self.env, depth, self.scramble_rng,
                                                           self.cfg["reset_attempt_limit"])
            self.rejected_starts += rejected
            self.episode_return = 0.
        epsilon = epsilon_at(self.global_step, self.cfg)
        action = (self.action_rng.randrange(12) if self.action_rng.random() < epsilon
                  else greedy(self.model, self.obs, self.cfg["device"]))
        next_obs, reward, terminated, truncated, _ = self.env.step(action)
        self.replay.add(self.obs, action, reward, next_obs, terminated)
        self.current["actions"].append(action)
        self.obs = next_obs
        self.global_step += 1
        self.episode_return += reward
        if self.global_step >= self.cfg["learning_starts"] and self.global_step % self.cfg["train_frequency"] == 0:
            self.last_metrics = update(self.model, self.target, self.optimizer, self.replay, self.cfg, self.cfg["device"])
            self.updates += 1
        if self.global_step % self.cfg["target_update_steps"] == 0:
            self.target.load_state_dict(self.model.state_dict())
        boundary = self.global_step == phase["end"] and self.global_step < self.cfg["total_steps"]
        budget_end = self.global_step == self.cfg["total_steps"]
        episode = None
        if terminated or truncated or boundary or budget_end:
            self.episodes += 1
            reason = ("success" if terminated else "time_limit" if truncated
                      else "stage_boundary" if boundary else "budget_end")
            episode = {"episode": self.episodes, "global_step": self.global_step,
                       "stage": phase["index"], "stage_step": self.global_step - phase["start"],
                       "max_depth": phase["max_depth"], "scramble_depth": self.current["depth"],
                       "episode_reward": self.episode_return, "episode_length": self.env.steps,
                       "success": int(terminated), "end_reason": reason}
            self.current = self.obs = None
        return {"global_step": self.global_step, "stage": phase["index"],
                "stage_step": self.global_step - phase["start"], "max_depth": phase["max_depth"],
                "epsilon": epsilon, **self.last_metrics, "updates": self.updates,
                "replay_size": self.replay.size, "episode": episode, "stage_boundary": boundary}

    def state_dict(self):
        return {"schema": "curriculum_dqn_v1", "config": self.cfg, "method": self.method, "seed": self.seed,
                "environment_hash": environment_hash(), "source_hash": source_hash(), "actions": list(ACTIONS),
                "model": self.model.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "replay": self.replay.state_dict(),
                "global_step": self.global_step, "updates": self.updates, "episodes": self.episodes,
                "stage": self.learned_phase, "next_stage": self.phase,
                "stage_step": self.global_step - self.learned_phase["start"],
                "epsilon_schedule": {"type": "global_linear", "next_epsilon": epsilon_at(self.global_step, self.cfg)},
                "current": self.current, "episode_return": self.episode_return,
                "last_metrics": self.last_metrics, "rejected_starts": self.rejected_starts,
                "depth_rng": self.depth_rng.getstate(), "scramble_rng": self.scramble_rng.getstate(),
                "action_rng": self.action_rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.cfg["device"] == "cuda" else []}

    def save(self, path, exclusive=False):
        atomic_checkpoint(path, self.state_dict(), exclusive)

    @classmethod
    def restore(cls, path, cfg=None, method=None, seed=None):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data.get("schema") != "curriculum_dqn_v1" or data["environment_hash"] != environment_hash()
                or data["source_hash"] != source_hash() or data["actions"] != list(ACTIONS)):
            raise ValueError("Checkpoint code/environment/schema mismatch")
        if cfg is not None and data["config"] != cfg:
            raise ValueError("Resume requires identical config and budget")
        if (method is not None and method != data["method"]) or (seed is not None and seed != data["seed"]):
            raise ValueError("Method/seed mismatch")
        engine = cls(data["config"], data["method"], data["seed"])
        engine.model.load_state_dict(data["model"])
        engine.target.load_state_dict(data["target"])
        engine.optimizer.load_state_dict(data["optimizer"])
        engine.replay.load_state_dict(data["replay"])
        for key in ("global_step", "updates", "episodes", "current", "episode_return", "last_metrics", "rejected_starts"):
            setattr(engine, key, data[key])
        for key in ("depth_rng", "scramble_rng", "action_rng"):
            getattr(engine, key).setstate(data[key])
        if engine.current is not None:
            engine.obs, _ = engine.env.reset(seed=engine.current["scramble_seed"],
                                           options={"scramble_length": engine.current["depth"]})
            for action in engine.current["actions"]:
                engine.obs, _, terminated, truncated, _ = engine.env.step(action)
                if terminated or truncated:
                    raise ValueError("Invalid active episode in checkpoint")
        torch.set_rng_state(data["torch_rng"])
        if engine.cfg["device"] == "cuda":
            torch.cuda.set_rng_state_all(data["cuda_rng"])
        return engine
