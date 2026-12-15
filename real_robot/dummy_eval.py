"""Track 1 Real-Robot Console submission adapter for ACT and DP-CNN policies."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BUNDLE_DIR = Path(__file__).resolve().parent
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))

from training.checkpoint import load_policy  # noqa: E402

_MODEL_CACHE: dict[tuple[str, str], tuple[torch.nn.Module, dict]] = {}
_WARMED_KEYS: set[tuple[str, str]] = set()


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"
    policy_set: str | None = None


def _resolve_device() -> torch.device:
    if not torch.cuda.is_available() or os.environ.get("TRACK1_DEVICE", "").strip().lower() == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    req = os.environ.get("TRACK1_DEVICE", "auto").strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_checkpoints_map(device: torch.device, policy_set: str | None = None) -> dict[str, str]:
    custom = os.environ.get("TRACK1_CHECKPOINTS_JSON", "").strip()
    cfg_path = Path(custom) if custom else (BUNDLE_DIR / "checkpoints.json")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "sets" in data:
        req_set = (policy_set or os.environ.get("TRACK1_POLICY_SET", "") or data.get("default", "auto")).strip()
        if req_set == "auto":
            if device.type == "cuda":
                set_name = data.get("gpu_default", "dp_cnn")
            else:
                set_name = data.get("cpu_default", "act")
        else:
            set_name = req_set
        if set_name not in data["sets"]:
            raise KeyError(f"Unknown TRACK1_POLICY_SET={set_name!r}. Available: {list(data['sets'])}")
        mapping = data["sets"][set_name]
    else:
        mapping = data
    resolved = {}
    for task, rel_or_abs in mapping.items():
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = (cfg_path.parent / p).resolve()
        resolved[task] = str(p)
    return resolved


def _infer_task(prompt: str, policy_type: str) -> str:
    p = (prompt or "").strip().lower()
    if "sort" in p:
        return "sort"
    if "stack" in p:
        return "stack"
    if "lift" in p:
        return "lift"
    if policy_type == "dual_arm":
        return "sort"
    raise ValueError(f"Cannot infer Track 1 task from prompt={prompt!r} (policy_type={policy_type!r})")


def _get_model(task: str, device: torch.device, policy_set: str | None = None) -> tuple[torch.nn.Module, dict]:
    ckpt_map = _load_checkpoints_map(device, policy_set=policy_set)
    if task not in ckpt_map:
        raise KeyError(f"Task {task!r} missing from checkpoints config: {list(ckpt_map)}")
    ckpt_path = ckpt_map[task]
    cache_key = (ckpt_path, str(device))
    if cache_key not in _MODEL_CACHE:
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = load_policy(saved, device)
        model.eval()
        protocol = dict(saved["protocol"])
        _MODEL_CACHE[cache_key] = (model, protocol)
    if cache_key not in _WARMED_KEYS:
        model, _ = _MODEL_CACHE[cache_key]
        cfg = model.cfg
        dummy_img = torch.zeros((1, cfg.n_obs_steps, len(cfg.cameras), 3, *cfg.image_hw), dtype=torch.uint8, device=device)
        dummy_st = torch.zeros((1, cfg.n_obs_steps, cfg.state_dim), dtype=torch.float32, device=device)
        with torch.inference_mode():
            model.predict_chunk({"images": dummy_img, "state": dummy_st})
        _WARMED_KEYS.add(cache_key)
    return _MODEL_CACHE[cache_key]


def _upsample_chunk(current_state: np.ndarray, chunk: np.ndarray, src_fps: float, dst_fps: float = 30.0) -> np.ndarray:
    """Linearly interpolate a lower-rate chunk (e.g. 10 Hz) to 30 Hz without time warp."""
    ratio = max(1, int(round(dst_fps / src_fps)))
    if ratio <= 1:
        return chunk
    out = []
    prev = current_state
    for target in chunk:
        for k in range(1, ratio + 1):
            alpha = k / ratio
            out.append(prev + alpha * (target - prev))
        prev = target
    return np.stack(out, axis=0).astype(np.float32)


def _clamp_normalized(actions: np.ndarray) -> np.ndarray:
    out = actions.copy()
    for arm_offset in range(0, out.shape[1], 6):
        out[:, arm_offset : arm_offset + 5] = np.clip(out[:, arm_offset : arm_offset + 5], -100.0, 100.0)
        out[:, arm_offset + 5] = np.clip(out[:, arm_offset + 5], 0.0, 100.0)
    return out


class DummyPolicy:
    def __init__(self, config: DummyPolicyConfig):
        self.config = config
        self.device = _resolve_device()
        self.normalized = True
        self.scales = None
        self._last_target: np.ndarray | None = None
        ckpt_map = _load_checkpoints_map(self.device, policy_set=config.policy_set)
        preload_tasks = ("sort",) if config.policy_type == "dual_arm" else ("lift", "stack")
        for task in preload_tasks:
            if task in ckpt_map and Path(ckpt_map[task]).is_file():
                _get_model(task, self.device, policy_set=config.policy_set)

    def reset(self):
        self._last_target = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = {k: np.asarray(v, dtype=np.float32) for k, v in scales.items()}

    def _apply_slew_limit(self, chunk: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        env_val = os.environ.get("TRACK1_MAX_STEP_DELTA", "").strip()
        max_arm = float(env_val) if env_val else 8.0
        if max_arm <= 0:
            self._last_target = chunk[-1].copy()
            return chunk
        max_grip = max(15.0, max_arm)
        limits = np.full(chunk.shape[1], max_arm, dtype=np.float32)
        limits[5::6] = max_grip
        out = chunk.copy()
        prev = current_state if self._last_target is None else self._last_target
        for t in range(len(out)):
            delta = np.clip(out[t] - prev, -limits, limits)
            out[t] = prev + delta
            prev = out[t]
        self._last_target = out[-1].copy()
        return out

    def get_action(self, observation: dict) -> np.ndarray:
        task = _infer_task(observation.get("prompt", ""), self.config.policy_type)
        model, protocol = _get_model(task, self.device, policy_set=self.config.policy_set)
        cfg = model.cfg

        state_dict = observation["state"]
        if self.config.policy_type == "dual_arm":
            state_vec = np.concatenate([
                np.asarray(state_dict["left_arm"], dtype=np.float32),
                np.asarray(state_dict["right_arm"], dtype=np.float32),
            ], axis=0)
        else:
            state_vec = np.asarray(state_dict["right_arm"], dtype=np.float32)

        h, w = cfg.image_hw
        images_dict = observation["images"]
        cam_frames = []
        for cam in cfg.cameras:
            if cam not in images_dict:
                raise KeyError(f"Expected camera {cam!r} in observation[images], got {list(images_dict)}")
            rgb = images_dict[cam]
            if rgb.shape[:2] != (h, w):
                rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
            cam_frames.append(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

        img_tensor = torch.from_numpy(np.stack(cam_frames, axis=0))[None, None].to(self.device)
        state_tensor = torch.from_numpy(state_vec)[None, None].to(self.device)

        with torch.inference_mode():
            pred = model.predict_chunk({"images": img_tensor, "state": state_tensor})
        chunk = pred[0].detach().cpu().numpy().astype(np.float32)

        horizon_override = os.environ.get("TRACK1_EXEC_HORIZON", "").strip()
        horizon = int(horizon_override) if horizon_override else int(protocol.get("execution_horizon", 12))
        horizon = max(1, min(horizon, len(chunk)))
        chunk = chunk[:horizon]

        src_fps = float(protocol.get("fps", 30.0))
        if src_fps < 25.0:
            chunk = _upsample_chunk(state_vec, chunk, src_fps=src_fps, dst_fps=30.0)

        if not np.isfinite(chunk).all():
            raise ValueError("Model predicted non-finite joint targets")
        chunk = _clamp_normalized(chunk)
        chunk = self._apply_slew_limit(chunk, state_vec)
        return _clamp_normalized(chunk)
