"""3D integration: python viewer_3d.py --policy agent:choose_action"""
import os
from pathlib import Path
import torch
from dqn_model import load_model, greedy_action

_model = None


def choose_action(observation):
    global _model
    if _model is None:
        torch.set_num_threads(2)
        default = Path(__file__).resolve().parent / "runs" / "latest.pt"
        path = Path(os.environ.get("CUBE_CHECKPOINT", str(default)))
        if not path.is_file():
            raise FileNotFoundError(f"Train first: checkpoint does not exist: {path}")
        _model, _ = load_model(path)
    return greedy_action(_model, observation)
