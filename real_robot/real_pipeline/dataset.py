"""LeRobot v3.0 real-world dataset loader for Track 1 SO-101 tasks (native 30 Hz, normalized units)."""
from __future__ import annotations

import json
import random
import sys
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, default_collate

REPO_ROOT = Path("/root/autodl-tmp/eai_real/EmbodiedAI_project")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demos.normalization import normalize_episodes

REAL_DATA_ROOT = Path("/root/autodl-tmp/eai_real/real_data/eai")

TASK_SPECS = {
    "lift": {
        "cameras": ("wrist", "front"),
        "camera_map": {"wrist": "observation.images.wrist", "front": "observation.images.front"},
        "joint_names": ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
        "prompt": "lift the cube",
    },
    "stack": {
        "cameras": ("wrist", "front"),
        "camera_map": {"wrist": "observation.images.wrist", "front": "observation.images.front"},
        "joint_names": ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
        "prompt": "stack the red cube on the green cube",
    },
    "sort": {
        "cameras": ("left_wrist", "right_wrist", "front"),
        "camera_map": {
            "left_wrist": "observation.images.left_wrist",
            "right_wrist": "observation.images.right_wrist",
            "front": "observation.images.front",
        },
        "joint_names": tuple(
            f"{side}_{j}"
            for side in ("left", "right")
            for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        ),
        "prompt": "sort the cubes by color",
    },
}


def load_task_episodes(task: str, image_hw=(240, 320), min_length: int = 60, min_joint_range: float = 10.0):
    """Load all valid episodes for a task into RAM, pre-resized to image_hw (uint8 CHW)."""
    spec = TASK_SPECS[task]
    tdir = REAL_DATA_ROOT / task
    ep_df = pd.concat([pd.read_parquet(p) for p in sorted((tdir / "meta/episodes").rglob("*.parquet"))], ignore_index=True)
    ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)
    df = pd.concat([pd.read_parquet(p) for p in sorted((tdir / "data").rglob("*.parquet"))], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)

    # Decode each camera video file in parallel and slice by episode order in that file.
    cam_ep_frames = {cam: {} for cam in spec["cameras"]}
    h, w = image_hw

    def decode_video_file(cam_key: str, lerobot_cam: str, fidx: int, ep_rows: list[tuple[int, int]]):
        vf = tdir / "videos" / lerobot_cam / "chunk-000" / f"file-{int(fidx):03d}.mp4"
        decoded = []
        with av.open(str(vf)) as container:
            for frame in container.decode(video=0):
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape[:2] != (h, w):
                    arr = np.asarray(Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR))
                # Store as uint8 CHW for instant zero-copy tensor conversion
                decoded.append(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        total = len(decoded)
        expected = sum(length for _, length in ep_rows)
        if total != expected:
            raise RuntimeError(f"Frame count mismatch in {vf}: decoded {total} vs expected {expected}")
        cursor = 0
        out = {}
        for ep_idx, length in ep_rows:
            out[ep_idx] = np.stack(decoded[cursor : cursor + length], axis=0)
            cursor += length
        return cam_key, out

    jobs = []
    for cam_key, lerobot_cam in spec["camera_map"].items():
        col_f = f"videos/{lerobot_cam}/file_index"
        col_t = f"videos/{lerobot_cam}/from_timestamp"
        for fidx, grp in ep_df.groupby(col_f):
            grp = grp.sort_values(col_t)
            ep_rows = [(int(r["episode_index"]), int(r["length"])) for _, r in grp.iterrows()]
            jobs.append((cam_key, lerobot_cam, int(fidx), ep_rows))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for cam_key, ep_map in pool.map(lambda j: decode_video_file(*j), jobs):
            cam_ep_frames[cam_key].update(ep_map)

    episodes = []
    skipped = []
    for _, erow in ep_df.iterrows():
        ep_idx = int(erow["episode_index"])
        sub = df[df["episode_index"] == ep_idx]
        state = np.stack(sub["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(sub["action"].to_numpy()).astype(np.float32)
        length = len(state)
        jrange = float((state.max(axis=0) - state.min(axis=0)).max())
        if length < min_length or jrange < min_joint_range:
            skipped.append((ep_idx, length, round(jrange, 2)))
            continue
        episodes.append({
            "episode_index": ep_idx,
            "length": length,
            "state": state,
            "action": action,
            "images": {cam: cam_ep_frames[cam][ep_idx] for cam in spec["cameras"]},
        })

    return episodes, skipped


def split_episodes(episodes: list[dict], val_ratio: float = 0.15, seed: int = 42):
    eps = sorted(episodes, key=lambda e: e["episode_index"])
    count = max(3, round(val_ratio * len(eps)))
    rng = random.Random(seed)
    val_ids = set()
    for i in range(count):
        group = eps[i * len(eps) // count : (i + 1) * len(eps) // count]
        val_ids.add(rng.choice(group)["episode_index"])
    train_eps = [e for e in eps if e["episode_index"] not in val_ids]
    val_eps = [e for e in eps if e["episode_index"] in val_ids]
    return train_eps, val_eps


class RealDataset(Dataset):
    """In-memory window dataset matching EmbodiedAI_project collate/batch contract."""

    def __init__(self, task: str, episodes: list[dict], cfg, *, stats=None):
        self.task = task
        self.cfg = cfg
        self.prompt = TASK_SPECS[task]["prompt"]
        self.episodes = episodes
        self.states = [e["state"].copy() for e in episodes]
        self.actions = [e["action"].copy() for e in episodes]
        self.stats = normalize_episodes(self.states, self.actions, stats, getattr(cfg, "normalization", "zscore"))
        self.ends = np.cumsum([len(s) for s in self.states]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        ep = bisect_right(self.ends, index)
        tick = index - (self.ends[ep - 1] if ep else 0)
        n = self.cfg.n_obs_steps
        indices = np.arange(tick + 1 - n, tick + 1)
        obs_pad = indices < 0
        indices = indices.clip(min=0)

        ep_imgs = self.episodes[ep]["images"]
        # [n_obs, n_cams, 3, H, W] uint8
        rgb = np.stack([[ep_imgs[cam][t] for cam in self.cfg.cameras] for t in indices], axis=0)
        chunk = np.zeros((self.cfg.chunk_size, self.cfg.state_dim), np.float32)
        labels = self.actions[ep][tick : tick + self.cfg.chunk_size]
        chunk[: len(labels)] = labels
        if self.cfg.pad_mode == "replicate":
            chunk[len(labels) :] = labels[-1]
        row = {
            "images": rgb,
            "state": self.states[ep][indices],
            "obs_pad": obs_pad,
            "action": chunk,
            "task": self.task,
            "prompt": self.prompt,
        }
        if self.cfg.pad_mode == "zero":
            row["pad"] = np.arange(len(chunk)) >= len(labels)
        return row


def collate_windows(rows):
    steps = rows[0]["images"].shape[0]
    images = [default_collate([row["images"][t] for row in rows]) for t in range(steps)]
    batch = {key: default_collate([row[key] for row in rows]) for key in rows[0] if key != "images"}
    batch["images"] = images[0][:, None] if steps == 1 else torch.stack(images, dim=1)
    return batch
