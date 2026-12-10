"""Windows never cross an episode boundary. Images use [time, camera, channel, H, W]."""
from bisect import bisect_right

import h5py
import numpy as np
import torch
from torch.utils.data import default_collate

from .images import resize_rgb
from .frame_cache import mapped


def history_indices(tick, count):
    if count < 1 or tick < 0:
        raise ValueError("Expected a nonnegative tick and a positive history length")
    indices = np.arange(tick + 1 - count, tick + 1)
    return indices.clip(min=0), indices < 0


def collate_windows(rows):
    """Collate camera tensors per tick using the original ACT loader's memory layout.

    PyTorch's default stacking of an additional history dimension changes the RGB
    strides and the convolution kernel even when N=1. Preserve the single-tick
    stacking path in both the main process and DataLoader workers.
    """
    steps = rows[0]["images"].shape[0]
    images = [default_collate([row["images"][t] for row in rows]) for t in range(steps)]
    batch = {key: default_collate([row[key] for row in rows]) for key in rows[0] if key != "images"}
    batch["images"] = images[0][:, None] if steps == 1 else torch.stack(images, dim=1)
    return batch


class EpisodeWindows:
    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect_right(self.ends, index)
        tick = index - (self.ends[ep - 1] if ep else 0)
        indices, obs_pad = history_indices(tick, self.cfg.n_obs_steps)
        if self.cached:
            rgb = np.stack([[mapped(self.cached[ep][name])[t] for name in self.cfg.cameras] for t in indices])
        else:
            with h5py.File(self.paths[ep], "r") as f:
                images = f["observations/images"]
                rgb = np.stack([[resize_rgb(images[name][t], self.cfg.image_hw)
                                 for name in self.cfg.cameras] for t in indices])
        chunk = np.zeros((self.cfg.chunk_size, self.cfg.state_dim), np.float32)
        labels = self.actions[ep][tick:tick + self.cfg.chunk_size]
        chunk[:len(labels)] = labels
        if self.cfg.pad_mode == "replicate":
            chunk[len(labels):] = labels[-1]
        row = dict(images=rgb.transpose(0, 1, 4, 2, 3), state=self.states[ep][indices],
                   obs_pad=obs_pad, action=chunk)
        if self.cfg.pad_mode == "zero":
            row["pad"] = np.arange(len(chunk)) >= len(labels)
        row.update(task=self.task, prompt=self.prompts[ep])
        return row
