"""Exported at bundle root. The V2 console loads this file with importlib."""
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deployment.observation import predict, task_for, unpack
from deployment.runtime import load_task


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.normalized = False
        self.task = None

    def enable_normalized(self):
        self.normalized = True

    def get_action(self, observation):
        if not self.normalized:
            raise RuntimeError("Enable --normalized in the Track 1 V2 console")
        task = task_for(observation["prompt"], self.config.policy_type)
        if self.task is not None and self.task != task:
            raise ValueError("Reset the policy before changing tasks")
        self.task = task
        frames, state = unpack(task, observation)
        model, horizon, device = load_task(ROOT, task)
        # V2 performs a check pass before run and consumes these rows one by one.
        # It applies the live calibration limits and requests a fresh chunk when empty.
        return predict(model, frames, state, device)[:horizon].copy()
