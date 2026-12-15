"""Small per-episode numeric HDF5 files with frame ranges into original AV1 files."""
import json
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from training.files import file_digest, read_json
from .frame_cache import cache_directory, check_space, prepare_camera
from .normalization import normalize_episodes
from .real_protocol import REAL, PROMPTS, check_values, real_sensors, require_real
from .windows import EpisodeWindows


def read_episode(batch, task, record):
    batch = Path(batch).resolve()
    path = (batch / record["hdf5"]).resolve()
    if path.parent != batch / task or not path.is_file() or file_digest(path) != record["sha256"]:
        raise ValueError(f"Missing, moved or changed demonstration: {path}")
    cams, joints = real_sensors(task)
    n = record["ticks"]
    with h5py.File(path, "r") as f:
        a = f.attrs
        require_real(a)
        if (a["task"] != task or a["episode_index"] != record["episode_index"]
                or a["prompt"] not in PROMPTS[task] or a["prompt"] != record["prompt"]
                or tuple(json.loads(a["joint_names"])) != joints or tuple(json.loads(a["camera_names"])) != cams
                or json.loads(a["videos"]) != record["videos"] or set(record["videos"]) != set(cams)
                or not 0 <= record["start"] < n or not np.array_equal(f["frame_index"][:], np.arange(n))
                or not np.allclose(f["timestamp"][:], np.arange(n) / REAL["fps"], atol=1e-5, rtol=0)):
            raise ValueError(f"Invalid real episode metadata: {path}")
        state, action = (f[k][:].astype(np.float32) for k in ("observations/state", "action"))
    for values in (state, action):
        check_values(values, (n, len(joints)))
    start = record["start"]
    return state[start:], action[start:]


class VideoFrames:
    """Seek to the preceding keyframe and verify every decoded presentation time."""
    def __init__(self, batch, video, start, count):
        self.path = (Path(batch) / video["path"]).resolve()
        if not self.path.is_relative_to((Path(batch) / "source" / "eai").resolve()):
            raise ValueError("Video path outside LeRobot source")
        self.first = video["first"] + start
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        import av
        fps = REAL["fps"]
        expected = self.first
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            if expected:
                container.seek(int(expected / (stream.time_base * fps)), stream=stream, backward=True)
            for frame in container.decode(stream):
                index = frame.pts * frame.time_base * fps
                if index < self.first:
                    continue
                if index != expected or (frame.width, frame.height) != (640, 480):
                    raise ValueError(f"Camera alignment error at {expected} in {self.path}")
                yield frame.to_ndarray(format="rgb24")
                expected += 1
                if expected == self.first + self.count:
                    return
        raise ValueError(f"Truncated video at {expected} in {self.path}")


def verify_videos(batch, task, records):
    videos = read_json(batch / "manifest.json")["tasks"][task]["videos"]
    checked = set()
    for record in records:
        for cam, video in record["videos"].items():
            name = video["path"]
            root = (batch / "source" / "eai" / task / "videos" / f"observation.images.{cam}").resolve()
            path = (batch / name).resolve()
            if (not path.is_relative_to(root) or name not in videos or video["first"] < 0
                    or video["first"] + record["ticks"] > videos[name]["frames"]):
                raise ValueError(f"Invalid episode range in {name}")
            if name not in checked and file_digest(path) != videos[name]["sha256"]:
                raise ValueError(f"Video checksum mismatch: {path}")
            checked.add(name)


def prepare_videos(batch, task, records, cfg):
    cams, joints = real_sensors(task)
    if tuple(cfg.cameras) != cams or cfg.state_dim != len(joints):
        raise ValueError(f"Model sensors differ from real task {task}")
    verify_videos(batch, task, records)
    cache = cache_directory(batch, file_digest(batch / "manifest.json"), cfg.image_hw)
    jobs = []
    for r in sorted(records, key=lambda r: r["episode_index"]):
        for cam in cams:
            frames = VideoFrames(batch, r["videos"][cam], r["start"], r["ticks"] - r["start"])
            jobs.append((r, cam, frames))
    missing = sum(len(frames) for r, cam, frames in jobs
                  if not (cache / r["sha256"] / (cam + ".npy")).exists())
    check_space(cache, missing, cfg.image_hw)
    cached = {}
    for r, cam, frames in jobs:
        images = cached.setdefault(r["episode_index"], {})
        images[cam] = prepare_camera(cache, r["sha256"], cam, frames, cfg.image_hw)
    return cached


class RealDemonstrations(EpisodeWindows, Dataset):
    def __init__(self, batch, task, records, cfg, *, stats=None, cached=None):
        self.cfg, self.task = cfg, task
        self.prompts, self.paths, self.cached = [], [], []
        self.states, self.actions = [], []
        if not records:
            raise ValueError("Empty real split")
        if cached is None:
            cached = prepare_videos(batch, task, records, cfg)
        for r in records:
            state, action = read_episode(batch, task, r)
            self.prompts.append(r["prompt"])
            self.paths.append(batch / r["hdf5"])
            self.cached.append(cached[r["episode_index"]])
            self.states.append(state)
            self.actions.append(action)
        self.ends = np.cumsum([len(s) for s in self.states]).tolist()
        self.stats = normalize_episodes(self.states, self.actions, stats, cfg.normalization)
