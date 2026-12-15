"""Shared RGB and raw joint preprocessing for validation and the V2 console."""
import numpy as np
import torch

from demos.images import resize_rgb
from demos.real_protocol import PROMPTS, check_values, real_sensors


def task_for(prompt, policy_type):
    for task, phrases in PROMPTS.items():
        if prompt.strip().lower() in phrases:
            expected = "dual_arm" if task == "sort" else "single_arm"
            if policy_type == expected:
                return task
    raise ValueError(f"Unexpected {policy_type} prompt: {prompt!r}")


def unpack(task, obs):
    cams, joints = real_sensors(task)
    sides = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
    if (set(obs["images"]) != set(cams) or set(obs["state"]) - {"arm"} != set(sides)):
        raise ValueError(f"Observation does not match {task}")
    arms = [np.asarray(obs["state"][side], dtype=np.float32) for side in sides]
    if any(arm.shape != (6,) for arm in arms):
        raise ValueError("Expected one 6-vector per arm")
    state = np.concatenate(arms)
    check_values(state, (len(joints),))
    return [obs["images"][cam] for cam in cams], state


@torch.inference_mode()
def predict(model, frames, state, device, *, generator=None):
    cfg = model.cfg
    if len(frames) != len(cfg.cameras) or any(f.shape != (480, 640, 3) or f.dtype != np.uint8 for f in frames):
        raise ValueError("Expected one 480x640 uint8 RGB frame per camera")
    rgb = np.stack([resize_rgb(frame, cfg.image_hw) for frame in frames])
    obs = dict(images=torch.from_numpy(rgb.transpose(0, 3, 1, 2))[None, None].to(device),
               state=torch.as_tensor(state, dtype=torch.float32, device=device)[None, None],
               obs_pad=torch.zeros((1, 1), device=device, dtype=torch.bool))
    if generator is not None and getattr(model, "samples_action_noise", False):
        obs["action_noise"] = torch.randn((1, cfg.chunk_size, cfg.state_dim), device=device, generator=generator)
    # predict_chunk owns model normalization and returns absolute targets in the dataset's units.
    result = model.predict_chunk(obs).cpu().numpy()
    if result.shape != (1, cfg.chunk_size, cfg.state_dim) or not np.isfinite(result).all():
        raise ValueError("Invalid predicted action chunk")
    return result[0]
