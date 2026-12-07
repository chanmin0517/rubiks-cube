"""Shared network, encoding and checkpoint utilities (Python 3.10+)."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ACTIONS = ("U", "U'", "D", "D'", "L", "L'", "R", "R'", "F", "F'", "B", "B'")


def encode(states, device="cpu"):
    """(54,) or (batch, 54) colors -> (batch, 324) one-hot inputs."""
    x = torch.as_tensor(states, dtype=torch.long, device=device)
    return F.one_hot(x.reshape(-1, 54), num_classes=6).float().reshape(-1, 324)


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(324, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 12),
        )

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def greedy_action(model, observation, device="cpu"):
    return int(model(encode(observation, device)).argmax(dim=1).item())


def save_model(model, path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, "actions": list(ACTIONS),
               "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "metadata": metadata}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1 or payload.get("actions") != list(ACTIONS):
        raise ValueError("Unsupported checkpoint format or action order")
    model = QNetwork().to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload.get("metadata", {})
