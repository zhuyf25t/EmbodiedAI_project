"""Validate inference weights against recorded observations at each V2 query boundary."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from demos.dataset import batch_path, reuse_split
from demos.real_hdf5 import VideoFrames, read_episode, verify_videos
from demos.real_protocol import REAL, require_real
from deployment.checks import check_real
from deployment.observation import predict
from training.checkpoint import load_policy
from training.files import atomic_json, file_digest, read_json
from training.runtime import environment
from .real_metrics import measure, summarize
from .real_report import preview, write_report


def validate_split(batch, saved, split):
    p = saved["protocol"]
    cfg = check_real(saved, p["task"])
    require_real(split)
    reuse_split(batch, p["task"], split)
    if (split["manifest_sha256"] != p["manifest_sha256"] or split["stats"] != saved["stats"]
            or saved["training_data"] != split["train"]
            or p["validation_episodes"] != [r["episode_index"] for r in split["validation"]]):
        raise ValueError("Checkpoint does not match frozen training and validation data")
    return cfg


def write_csv(path, rows, fields=None):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(checkpoint, data, device, out=None, seeds=(42, 43, 44)):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    p = saved["protocol"]
    require_real(p)
    task, policy = p["task"], p["policy_type"]
    batch = batch_path(data, task)
    split = read_json(checkpoint.parent / "training_data.json")
    cfg = validate_split(batch, saved, split)
    records = split["validation"]
    verify_videos(batch, task, records)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique sampling seeds")
    out = out or (Path("output/real_eval") / checkpoint.parent.parent.name / task / policy / checkpoint.stem)
    out.mkdir(parents=True, exist_ok=False)
    (out / "predictions").mkdir()
    model = load_policy(saved, device)
    horizon = p["execution_horizon"]
    if not getattr(model, "samples_action_noise", False):
        seeds = seeds[:1]
    generators = {seed: torch.Generator(device=device).manual_seed(seed) for seed in seeds}
    rows, joints, events, latency, previews = [], [], [], [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for record in records:
        i = record["episode_index"]
        state, target = read_episode(batch, task, record)
        videos = [VideoFrames(batch, record["videos"][cam], record["start"], len(state)) for cam in cfg.cameras]
        chunks = {s: [] for s in seeds}
        pictures = []
        for t, frames in enumerate(zip(*videos, strict=True)):
            if t % horizon:
                continue
            if not latency:
                for _ in range(3):
                    predict(model, frames, state[t], device)
            for seed, generator in generators.items():
                start = perf_counter()
                chunks[seed].append(predict(model, frames, state[t], device, generator=generator))
                latency.append(1000 * (perf_counter() - start))
            pictures.append(preview(frames))
        for seed in seeds:
            metadata = dict(episode_index=i, seed=seed)
            pred = np.stack(chunks[seed])
            metrics, per_joint, timing, executed = measure(state, target, pred, horizon)
            rows.append({**metadata, **metrics})
            for data_rows, dest in ((per_joint, joints), (timing, events)):
                dest.extend(dict(**metadata, joint=p["joint_names"][r["joint_index"]], **r) for r in data_rows)
            np.savez_compressed(out / "predictions" / f"ep_{i:04d}_{seed}.npz", state=state,
                                action=target, predicted=pred, executed=executed, start=record["start"])
            if seed == seeds[0]:
                previews.append(dict(id=i, start=record["start"], pictures=pictures, state=state.round(3).tolist(),
                                     expert=target.round(3).tolist(), predicted=executed.round(3).tolist()))
        print(f"{task} ep {i} / {len(state)} ticks", flush=True)
    timing = dict(**environment(device), samples=len(latency), batch_size=1, warmup=3,
                  scope="RGB resize to CPU action chunk, excludes capture, AV1 decoding and console",
                  p50_ms=float(np.percentile(latency, 50)), p95_ms=float(np.percentile(latency, 95)),
                  tick_ms=1000 / REAL["fps"], chunk_ms=1000 * horizon / REAL["fps"],
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    summary = dict(task=task, policy=policy, epoch=saved["epoch"], checkpoint_sha256=file_digest(checkpoint),
                   manifest_sha256=split["manifest_sha256"], held_out=len(records), seeds=list(seeds),
                   execution_horizon=horizon, chunk_size=cfg.chunk_size, metrics=summarize(rows, events),
                   by_seed={s: summarize([r for r in rows if r["seed"] == s],
                                         [e for e in events if e["seed"] == s]) for s in seeds})
    write_csv(out / "episodes.csv", rows)
    write_csv(out / "joint_metrics.csv", joints)
    write_csv(out / "events.csv", events, ["episode_index", "seed", "joint", "joint_index", "event",
                                         "expert_tick", "predicted_tick", "delay_ms"])
    atomic_json(out / "latency.json", timing)
    write_report(out, summary, timing, p, previews)
    atomic_json(out / "summary.json", summary)
    print(out / "report.html", summary["metrics"], timing)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("run02"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, torch.device(args.device), args.out, args.seeds)


if __name__ == "__main__":
    main()
