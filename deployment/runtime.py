"""One cached model per task, with no action queue of its own."""
from functools import lru_cache
import os

import torch

from training.checkpoint import load_policy
from training.files import file_digest, read_json
from .checks import check_real


@lru_cache(maxsize=3)
def load_task(root, task):
    item = read_json(root / "deployment.json")["tasks"].get(task)
    if item is None:
        raise ValueError(f"No exported weights for {task}")
    path = root / "weights" / f"{task}.pt"
    if file_digest(path) != item["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {task}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    check_real(saved, task)
    if item["policy"] != saved["protocol"]["policy_type"]:
        raise ValueError("Unexpected policy type in bundle")
    device = torch.device(os.getenv("TRACK1_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    return load_policy(saved, device), saved["protocol"]["execution_horizon"], device
