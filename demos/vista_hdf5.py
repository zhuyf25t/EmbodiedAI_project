import json
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from training.files import file_digest
from contracts import CONTROL_HZ, SCENE_VERSION
from .normalization import normalize_episodes
from .split import sensors
from .windows import EpisodeWindows
from .frame_cache import cache_directory, prepare_camera


class Demonstrations(EpisodeWindows, Dataset):
    def __init__(self, batch, task, records, cfg, *, stats=None):
        self.cfg, self.task = cfg, task
        self.prompts = []
        self.paths, self.states, self.actions = [], [], []
        cameras, joints = sensors(task)
        if tuple(cfg.cameras) != cameras or cfg.state_dim != len(joints):
            raise ValueError(f"Model sensors differ from task {task}")
        batch = Path(batch).resolve()
        self.cached = []
        cache = (cache_directory(batch, file_digest(batch/"manifest.json"), cfg.image_hw)
                 if getattr(cfg, "normalization", "zscore") == "minmax" else None)
        for r in records:
            path = (batch / r["hdf5"]).resolve()
            ticks, seed, home = r["ticks"], r["seed"], r["home_end_frame"]
            if path.parent != batch / task or not path.is_file() or file_digest(path) != r["sha256"]:
                raise ValueError(f"Missing, moved or changed demonstration: {path}")
            with h5py.File(path, "r") as f:
                a = f.attrs
                if (a["task"] != task or a["scene_version"] != SCENE_VERSION or a["seed"] != seed
                        or a["fps"] != CONTROL_HZ or not 0 < home < ticks or a["home_end_frame"] != home
                        or tuple(json.loads(a["joint_names"])) != joints or tuple(json.loads(a["camera_names"])) != cameras
                        or json.loads(a["units"]) != (["rad"] * 5 + ["opening_0_1"]) * (len(joints) // 6)):
                    raise ValueError(f"Invalid demonstration metadata: {path}")
                self.prompts.append(str(a.get("prompt", "")))
                state = f["observations/state"][:].astype(np.float32)
                action = f["action"][:].astype(np.float32)
                if (state.shape != (ticks, len(joints)) or action.shape != state.shape
                        or not np.isfinite(state).all() or not np.isfinite(action).all()):
                    raise ValueError(f"Invalid state/action sequence: {path}")
                for cam in cameras:
                    images = f[f"observations/images/{cam}"]
                    if images.shape != (ticks, 480, 640, 3) or images.dtype != np.uint8:
                        raise ValueError(f"Invalid {cam} images: {path}")
                if cache is not None:
                    self.cached.append({cam: prepare_camera(cache, r["sha256"], cam, f[f"observations/images/{cam}"], cfg.image_hw)
                                        for cam in cameras})
            self.paths.append(path)
            self.states.append(state)
            self.actions.append(action)
        if not self.paths:
            raise ValueError("Empty episode split")
        self.ends = np.cumsum([len(s) for s in self.states]).tolist()
        self.stats = normalize_episodes(self.states, self.actions, stats, getattr(cfg, "normalization", "zscore"))
