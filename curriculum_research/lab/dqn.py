import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def encode(states, device="cpu"):
    x = torch.as_tensor(np.asarray(states), dtype=torch.long, device=device)
    return F.one_hot(x.reshape(-1, 54), num_classes=6).float().reshape(-1, 324)


class QNetwork(nn.Module):
    def __init__(self, hidden_sizes=(256, 256)):
        super().__init__()
        layers, previous = [], 324
        for width in hidden_sizes:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.append(nn.Linear(previous, 12))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def greedy(model, state, device="cpu"):
    return int(model(encode(state, device)).argmax(dim=1).item())


def epsilon_at(step, cfg):
    fraction = min(1., max(0., step / cfg["epsilon_decay_steps"]))
    return cfg["epsilon_start"] + fraction * (cfg["epsilon_end"] - cfg["epsilon_start"])


class ReplayBuffer:
    """Compact uint8 observations; transitions are owned copies, not references."""
    def __init__(self, capacity, seed):
        self.capacity, self.size, self.position = capacity, 0, 0
        self.states = np.empty((capacity, 54), dtype=np.uint8)
        self.next_states = np.empty((capacity, 54), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, terminated):
        i = self.position
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.terminated[i] = next_state, terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        indices = self.rng.sample(range(self.size), batch_size)
        return (encode(self.states[indices], device),
                torch.as_tensor(self.actions[indices], device=device),
                torch.as_tensor(self.rewards[indices], device=device),
                encode(self.next_states[indices], device),
                torch.as_tensor(self.terminated[indices], device=device))

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "position": self.position,
                "rng": self.rng.getstate(), "arrays": {
                    name: torch.from_numpy(getattr(self, name)[:self.size].copy())
                    for name in ("states", "next_states", "actions", "rewards", "terminated")}}

    def load_state_dict(self, data):
        if data["capacity"] != self.capacity:
            raise ValueError("Replay capacity mismatch")
        self.size, self.position = data["size"], data["position"]
        self.rng.setstate(data["rng"])
        for name, tensor in data["arrays"].items():
            getattr(self, name)[:self.size] = tensor.cpu().numpy()


def td_targets(rewards, terminated, future_values, gamma):
    # Truncation at the episode limit is not a terminal state of the cube MDP.
    return rewards + gamma * (~terminated).float() * future_values


def update(model, target, optimizer, replay, cfg, device):
    states, actions, rewards, next_states, terminated = replay.sample(cfg["batch_size"], device)
    current = model(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        expected = td_targets(rewards, terminated, target(next_states).max(1).values, cfg["gamma"])
    loss = F.smooth_l1_loss(current, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
    optimizer.step()
    return {"td_loss": float(loss.item()), "mean_q": float(current.detach().mean().item())}
