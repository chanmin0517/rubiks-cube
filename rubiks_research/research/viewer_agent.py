"""Optional adapter for the existing parent project's 3D viewer."""
import os
from pathlib import Path
from .common import environment_hash

_model = None


def choose_action(observation):
    global _model
    import torch
    from .dqn import QNetwork, greedy
    if _model is None:
        path = os.environ.get("CUBE_RESEARCH_CHECKPOINT")
        if not path:
            raise ValueError("Set CUBE_RESEARCH_CHECKPOINT to a new research checkpoint first")
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
        if data.get("schema") != 2 or data["environment_hash"] != environment_hash():
            raise ValueError("Wrong research checkpoint/environment")
        torch.set_num_threads(data["config"]["torch_threads"])
        _model = QNetwork(data["config"]["hidden_sizes"])
        _model.load_state_dict(data["model"])
        _model.eval()
    return greedy(_model, observation)
