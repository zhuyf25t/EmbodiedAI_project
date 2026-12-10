"""Package one completed training run and its held-out rollouts for download."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from brains.vista.file_lock import FileLock
from collection.batch import batch_name
from training.files import atomic_json, file_digest, read_json


def package_run(rollout_dir, training_dir, destination):
    rollout_dir, training_dir, destination = map(Path, (rollout_dir, training_dir, destination))
    report = read_json(rollout_dir / "summary.json")
    policy, task = batch_name(report["policy"]), batch_name(report["task"])
    stem = f"{policy}-{task}"
    rows = report["episodes"]
    seeds = list(range(report["seed_start"], report["seed_end"] + 1))
    if not seeds or [row["seed"] for row in rows] != seeds or report["total"] != len(seeds):
        raise ValueError("Incomplete rollout seed list")
    # Keep the training metadata, best checkpoint and its reported size on the same epoch.
    with FileLock(training_dir / ".training.lock", timeout=0):
        runtime = read_json(training_dir / "runtime.json")
        recipe = read_json(training_dir / "recipe.json")
        from .select import checkpoint_path
        kind = report.get("checkpoint_kind", "best_loss")
        checkpoint = checkpoint_path(training_dir, kind, report["epoch"])
        if (runtime["policy"] != policy or runtime["task"] != task
                or (kind == "best_loss" and runtime["best_epoch"] != report["epoch"])
                or runtime["epoch"] != recipe["training"]["epochs"]
                or file_digest(checkpoint) != report["checkpoint_sha256"]):
            raise ValueError("Rollout must use the best checkpoint of this completed training run")
        epochs = []
        epoch_paths = []
        for epoch in range(1, runtime["epoch"] + 1):
            path = training_dir / f"epoch_{epoch:03d}.json"
            record = read_json(path)
            if record["epoch"] != epoch:
                raise ValueError(f"Unexpected epoch number in {path}")
            epochs.append({k: record[k] for k in ("epoch", "training", "validation", "train_seconds",
                          "validation_seconds", "train_samples_per_second", "peak_cuda_allocated_bytes")})
            epoch_paths.append(path)
        checkpoint_bytes = {p.name: p.stat().st_size for p in training_dir.glob("*.pt")}
        records = dict(policy=policy, task=task, runtime=runtime, recipe=recipe, epochs=epochs,
                       checkpoint_bytes=checkpoint_bytes, checkpoint_sha256=report["checkpoint_sha256"],
                       evaluation={k: report[k] for k in ("epoch", "seed_start", "seed_end", "policy_seed", "workers",
                                   "max_ticks", "successes", "total", "success_rate", "success_by_tick", "hardware",
                                   "rollout_wall_seconds", "inference")},
                       episodes=[{k: row[k] for k in ("seed", "success", "ticks", "reason", "video_frames") if k in row} for row in rows])
        metadata_paths = [training_dir / name for name in ("recipe.json", "training_data.json", "runtime.json")]
        (destination / "records").mkdir(parents=True, exist_ok=True)
        archive_path = destination / f"{stem}.zip"
        with TemporaryDirectory(prefix=f".{stem}-", dir=destination) as scratch:
            temporary = Path(scratch) / archive_path.name
            with ZipFile(temporary, "x", compression=ZIP_DEFLATED, allowZip64=True) as archive:
                for name in ("summary.json", "success_by_tick.png"):
                    archive.write(rollout_dir / name, f"rollout/{name}")
                for row in rows:
                    seed = row["seed"]
                    outcome = "success" if row["success"] else "failure"
                    video = f"seed-{seed}-{outcome}.mp4"
                    if row.get("video", video) != video:
                        raise ValueError(f"Unexpected video name for seed {seed}")
                    trace = f"seed-{seed}.json"
                    episode = read_json(rollout_dir / trace)
                    if (any(episode[key] != row[key] for key in row if key in ("seed", "success", "ticks", "reason", "video", "video_frames"))
                            or len(episode["trace"]) != row["ticks"] or row.get("video_frames", row["ticks"] + 1) != row["ticks"] + 1):
                        raise ValueError(f"Episode trace disagrees with summary for seed {seed}")
                    if "video" in row:
                        archive.write(rollout_dir / video, f"rollout/{video}", compress_type=ZIP_STORED)
                    archive.write(rollout_dir / trace, f"rollout/{trace}")
                for path in metadata_paths + epoch_paths:
                    archive.write(path, f"training/{path.name}")
                archive.writestr("records.json", json.dumps(records, ensure_ascii=False, allow_nan=False, indent=2))
            with ZipFile(temporary) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise OSError(f"ZIP verification failed for {bad}")
            temporary.replace(archive_path)
        atomic_json(destination / "records" / f"{stem}.json", records)
    print(f"Download {archive_path} ({archive_path.stat().st_size:,} bytes)", flush=True)
    return archive_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout_dir", type=Path)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package_run(args.rollout_dir, args.training_dir, args.destination)
