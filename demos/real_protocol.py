"""Track 1 native units shared by the importer, training and the V2 adapter."""
import numpy as np

from contracts import CAMERAS, DUAL_CAMERAS, DUAL_JOINT_NAMES, JOINT_NAMES

FORMAT = "lerobot-batch-v1"
REAL = dict(domain="real", source="lerobot", fps=30, joint_units="normalized",
            gripper_units="percent", action_type="absolute", action_offset=0)
TASKS = ("lift", "stack", "sort")
PROMPTS = {"lift": ("lift the cube", "lift up the red cube"),
           "stack": ("stack the red cube on the green cube",),
           "sort": ("sort the cubes by color",)}


def real_sensors(task):
    if task not in TASKS:
        raise ValueError(f"Unsupported real task: {task}")
    if task == "sort":
        return DUAL_CAMERAS, DUAL_JOINT_NAMES
    return CAMERAS, JOINT_NAMES


def require_real(metadata):
    for key, expected in REAL.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Expected real {key}={expected}, got {metadata.get(key)}")


def outside_range(values):
    low = np.tile([-100] * 5 + [0], values.shape[-1] // 6)
    return (values < low) | (values > 100)


def check_values(values, shape):
    if (values.shape != shape or not np.isfinite(values).all() or outside_range(values).any()):
        raise ValueError(f"Expected finite normalized joint positions of shape {shape} and grippers in [0,100]")
