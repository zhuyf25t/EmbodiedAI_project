"""Import a Track 1 LeRobot v3 archive without materializing RGB image sequences."""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

from training.files import atomic_json, file_digest, read_json
from .quality import inspect_episode
from .real_protocol import FORMAT, PROMPTS, REAL, TASKS, check_values, real_sensors


def unpack(archive, target, root):
    with ZipFile(archive) as z:
        if sum(member.file_size for member in z.infolist()) + 128 * 2**20 > shutil.disk_usage(target).free:
            raise OSError("Insufficient space to extract source")
        for member in z.infolist():
            name = member.filename
            parts = PurePosixPath(name).parts
            if (not parts or parts[0] != root or ".." in parts or "\\" in name or ":" in name
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unexpected archive path: {name}")
            dest = target.joinpath(*parts)
            if not dest.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"Archive path outside target: {name}")
            if not member.is_dir():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def read_table(path):
    import pyarrow.parquet as pq
    return pq.ParquetFile(path).read()


def video_metadata(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if ((stream.width, stream.height) != (640, 480) or stream.average_rate != REAL["fps"]
                or not stream.frames or stream.start_time != 0):
            raise ValueError(f"Unexpected stream metadata: {path}")
        return dict(frames=stream.frames, sha256=file_digest(path))


def shard(row, prefix, ext):
    return f"chunk-{row[prefix+'/chunk_index']:03d}/file-{row[prefix+'/file_index']:03d}.{ext}"


def frame_at(seconds):
    frame = seconds * REAL["fps"]
    if abs(frame - round(frame)) > 1e-4:
        raise ValueError(f"Nonintegral video frame position: {seconds}")
    return round(frame)


def convert_task(batch, task, digest, trim, report):
    root = batch / "source" / "eai" / task
    info = read_json(root / "meta/info.json")
    cams, joints = real_sensors(task)
    features = info["features"]
    if info["codebase_version"] != "v3.0" or info["fps"] != REAL["fps"]:
        raise ValueError(f"Expected LeRobot v3.0 at 30 Hz: {task}")
    for name in ("observation.state", "action"):
        if features[name]["names"] != [j + ".pos" for j in joints]:
            raise ValueError(f"Wrong {name} order in {task}")
    for cam in cams:
        feature = features[f"observation.images.{cam}"]
        if feature["shape"] != [480, 640, 3] or feature["info"]["video.fps"] != REAL["fps"]:
            raise ValueError(f"Invalid {cam} video format")
    rows = [row for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
            for row in read_table(path).to_pylist()]
    rows.sort(key=lambda r: r["episode_index"])
    (batch / task).mkdir()
    records, videos, cursors = [], {}, {}
    table_path, offset, used = None, 0, 0
    for i, row in enumerate(rows):
        n = row["length"]
        if (i != row["episode_index"] or n < 1 or row["dataset_from_index"] != offset
                or row["dataset_to_index"] != offset + n or len(row["tasks"]) != 1
                or row["tasks"][0] not in PROMPTS[task]):
            raise ValueError(f"Unexpected episode metadata: {task}/{i}")
        path = root / "data" / shard(row, "data", "parquet")
        if path != table_path:
            if table_path is not None and used != len(table):
                raise ValueError(f"Unused rows in {table_path}")
            table_path, table, used = path, read_table(path), 0
        data = table.slice(used, n)
        used += n
        frames = data["frame_index"].to_numpy()
        times = data["timestamp"].to_numpy()
        if (not np.array_equal(frames, np.arange(n)) or not np.all(data["episode_index"].to_numpy() == i)
                or not np.array_equal(data["index"].to_numpy(), offset + frames)
                or not np.allclose(times, frames / REAL["fps"], atol=1e-5, rtol=0)):
            raise ValueError(f"Time or row alignment error: {task}/{i}")
        offset += n
        state, action = (np.asarray(data[k].to_pylist(), dtype=np.float32)
                         for k in ("observation.state", "action"))
        for values in (state, action):
            check_values(values, (n, len(joints)))
        links = {}
        for cam in cams:
            prefix = f"videos/observation.images.{cam}"
            video = root / prefix / shard(row, prefix, "mp4")
            key = video.relative_to(batch).as_posix()
            if key not in videos:
                videos[key] = video_metadata(video)
                cursors[key] = 0
            first, stop = (frame_at(row[f"{prefix}/{k}_timestamp"]) for k in ("from", "to"))
            if first != cursors[key] or stop - first != n or stop > videos[key]["frames"]:
                raise ValueError(f"Misaligned video range: {task}/{i}/{cam}")
            links[cam] = dict(path=key, first=first)
            cursors[key] = stop
        q = inspect_episode(task, i, state, action, digest)
        report.append(q)
        start = min(trim, q["initial_wait_ticks"], n - 1)
        prompt = row["tasks"][0]
        path = batch / task / f"ep_{i:04d}.h5"
        with h5py.File(path, "x") as f:
            f.attrs.update(**REAL, task=task, episode_index=i, prompt=prompt,
                           camera_names=json.dumps(cams), joint_names=json.dumps(joints), videos=json.dumps(links))
            f["observations/state"], f["action"] = state, action
            f["timestamp"], f["frame_index"] = times, frames
        records.append(dict(episode_index=i, hdf5=path.relative_to(batch).as_posix(), ticks=n,
                            sha256=file_digest(path), prompt=prompt, videos=links, start=start,
                            flags=q["flags"], excluded=q["excluded"]))
    if (len(records) != info["total_episodes"] or offset != info["total_frames"] or used != len(table)
            or any(cursors[k] != v["frames"] for k, v in videos.items())):
        raise ValueError(f"Source coverage mismatch in {task}")
    return dict(cameras=list(cams), joint_names=list(joints), episodes=records, videos=videos, ticks=offset)


def verify_existing(batch, identity):
    manifest = read_json(batch / "manifest.json")
    if any(manifest.get(k) != v for k, v in identity.items()):
        raise FileExistsError(f"Different dataset already at {batch}. Choose another --out.")
    for name, digest in manifest["source_files"].items():
        path = (batch / name).resolve()
        if not path.is_relative_to(batch.resolve()) or file_digest(path) != digest:
            raise ValueError(f"Changed source or report: {name}")
    from .real_hdf5 import read_episode
    for task in TASKS:
        for record in manifest["tasks"][task]["episodes"]:
            read_episode(batch, task, record)
    return manifest


def convert(archive, dest, trim=0):
    if trim < 0:
        raise ValueError("Negative trim")
    digest = file_digest(archive)
    identity = dict(format=FORMAT, name=dest.name, **REAL, archive_sha256=digest, trim_wait_ticks=trim)
    if dest.exists():
        return verify_existing(dest, identity)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".import-") as tmp:
        batch = Path(tmp) / dest.name
        source = batch / "source"
        source.mkdir(parents=True)
        unpack(archive, source, "eai")
        report = []
        tasks = {task: convert_task(batch, task, digest, trim, report) for task in TASKS}
        atomic_json(batch / "quality_report.json", report)
        with (batch / "quality_report.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=report[0].keys())
            writer.writeheader()
            for row in report:
                writer.writerow({**row, "flags": ",".join(row["flags"])})
        sources = {f.relative_to(batch).as_posix(): file_digest(f)
                   for f in sorted(batch.rglob("*")) if f.is_file() and f.suffix != ".h5"}
        manifest = dict(**identity, tasks=tasks, source_files=sources)
        atomic_json(batch / "manifest.json", manifest)
        batch.rename(dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/sources/track1/dataset.zip"))
    parser.add_argument("--out", type=Path, default=Path("run02"))
    parser.add_argument("--trim-wait-ticks", type=int, default=0, help="Maximum leading static ticks to skip")
    args = parser.parse_args()
    dest = Path("data") / args.out if args.out.parent == Path(".") else args.out
    manifest = convert(args.source, dest, args.trim_wait_ticks)
    for name, task in manifest["tasks"].items():
        print(name, len(task["episodes"]), "episodes,", task["ticks"], "ticks, excluded",
              [r["episode_index"] for r in task["episodes"] if r["excluded"]])


if __name__ == "__main__":
    main()
