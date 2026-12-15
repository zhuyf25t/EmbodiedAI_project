"""Atomic, reusable resize cache. Each worker maps only the files it uses."""
from functools import lru_cache
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from brains.vista.file_lock import FileLock
from .images import resize_rgb


@lru_cache(maxsize=24)
def _worker_map(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def mapped(path):
    from torch.utils.data import get_worker_info
    if get_worker_info() is not None:
        return _worker_map(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def cache_directory(batch, digest, hw):
    root = Path(os.environ.get("EMBODIED_FRAME_CACHE", batch.parent / ".frame_cache"))
    return root / f"resize_v1_{digest}_{hw[0]}x{hw[1]}"


def check_space(folder, frames, hw):
    if frames:
        folder.mkdir(parents=True, exist_ok=True)
        required = frames * hw[0] * hw[1] * 3
        free = shutil.disk_usage(folder).free
        print(f"RGB cache: {required / 2**30:.2f} GiB new, {free / 2**30:.2f} GiB free at {folder}", flush=True)
        if free < required + 512 * 2**20:
            raise OSError("Insufficient cache space. Set EMBODIED_FRAME_CACHE to a larger local drive.")


def prepare_camera(folder, episode_sha, camera, images, hw):
    folder = folder / episode_sha
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (camera + ".npy")
    shape = (len(images), *hw, 3)
    if not dest.exists():
        with FileLock(dest.with_suffix(".lock"), timeout=600):
            if not dest.exists():
                with NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as f:
                    tmp = Path(f.name)
                try:
                    buf = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
                    try:
                        for i, frame in enumerate(images):
                            buf[i] = resize_rgb(frame, hw)
                        buf.flush()
                    finally:
                        del buf
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
    arr = mapped(dest)
    if arr.shape != shape or arr.dtype != np.uint8:
        raise ValueError(f"Incompatible cached RGB frames: {dest}")
    return dest
