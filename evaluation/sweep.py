"""Evaluate immutable candidate weights on the same simulation seeds."""
import argparse
import csv
import hashlib
import statistics
from pathlib import Path
from time import perf_counter

from brains.vista.file_lock import FileLock
from training.files import atomic_json, file_digest, read_json
from .checks import validate_checkpoint
from .metrics import summary
from .protocol import PROTOCOLS, independent, read_protocol, seeds
from .runner import SimPool

COLUMNS = ("policy", "task", "epoch", "checkpoint", "checkpoint_sha256", "seed_start", "seed_end",
           "episodes", "max_ticks", "successes", "success_rate", "mean_success_ticks", "median_success_ticks",
           "eval_seconds", "val_loss")


def evaluate_checkpoint(path, task, protocol, directory=None, device=None):
    import torch
    from scene.tasks import TASKS
    from training.checkpoint import load_policy
    from training.runtime import environment

    started = perf_counter()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    task = task or saved["protocol"]["task"]
    ids = seeds(protocol)
    cfg = validate_checkpoint(saved, task, ids)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    limit = protocol["max_ticks"] or TASKS[task].max_steps
    workers = min(protocol["workers"], len(ids))
    # Initializing a model for evaluation must preserve the training random stream.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        model = load_policy(saved, device)
        with SimPool(workers, cfg.image_hw, task, directory, n_obs_steps=cfg.n_obs_steps, max_ticks=limit,
                     video_seeds=set(ids[:protocol["video_seeds"]])) as pool:
            episodes = pool.evaluate(model, ids, device, saved["protocol"]["execution_horizon"],
                                     policy_seed=protocol["policy_seed"])
    ticks = [row["ticks"] for row in episodes if row["success"]]
    report = summary(episodes, max_ticks=limit)
    report.update(task=task, policy=saved["protocol"].get("policy_type", "act"), checkpoint=path.name,
                  epoch=saved["epoch"], checkpoint_sha256=digest, val_loss=saved["validation"].get("loss"),
                  protocol=saved["protocol"], evaluation_protocol=protocol, policy_seed=protocol["policy_seed"],
                  max_ticks=limit, seed_start=ids[0], seed_end=ids[-1], workers=workers, hardware=environment(device),
                  inference=pool.inference, mean_success_ticks=statistics.mean(ticks) if ticks else None,
                  median_success_ticks=statistics.median(ticks) if ticks else None,
                  videos=[e["video"] for e in episodes if "video" in e], rollout_wall_seconds=perf_counter()-started)
    return report


def record(row, run_dir):
    directory = Path(run_dir) / "sim_val"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / f"epoch_{row['epoch']:03d}.json", row)
    dest = directory / "val_rollout.csv"
    temp = dest.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, COLUMNS)
        writer.writeheader()
        for path in sorted(directory.glob("epoch_*.json")):
            data = read_json(path)
            line = {**data, "episodes": data["total"], "eval_seconds": data["rollout_wall_seconds"]}
            writer.writerow({k: line[k] for k in COLUMNS})
    temp.replace(dest)


def assess(path, task, protocol, device=None):
    directory = path.parent / "sim_val"
    directory.mkdir(exist_ok=True)
    with FileLock(directory / ".lock", timeout=0):
        previous = directory / (path.stem.replace("ckpt_", "") + ".json")
        if previous.exists():
            report = read_json(previous)
            if report["evaluation_protocol"] != protocol:
                raise ValueError("Use a separate run for a different validation protocol")
            if report["checkpoint_sha256"] == file_digest(path):
                record(report, path.parent)
                return report
        result = evaluate_checkpoint(path, task, protocol, device=device)
        record(result, path.parent)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol = read_protocol(args.protocol)
    independent(protocol, read_protocol(PROTOCOLS / "sim_test.yaml"))
    for path in sorted(args.run.glob("ckpt_epoch_*.pt")):
        assess(path, args.run.name, protocol)


if __name__ == "__main__":
    main()
