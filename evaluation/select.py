import csv
from pathlib import Path
from training.files import atomic_json, file_digest, read_json


def select(run):
    directory = Path(run) / "sim_val"
    with (directory / "val_rollout.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    winner = min(rows, key=lambda r: (-int(r["successes"]), float(r["mean_success_ticks"] or "inf"), int(r["epoch"])))
    chosen = dict(epoch=int(winner["epoch"]), checkpoint=winner["checkpoint"],
                  checkpoint_sha256=winner["checkpoint_sha256"], success_rate=float(winner["success_rate"]))
    atomic_json(directory / "selection.json", {"rollout_best": chosen})
    return chosen


def checkpoint_path(run, kind, epoch=None):
    run = Path(run)
    if kind == "best_loss":
        path = run / "best_loss.pt"
        return path if path.exists() or not (run / "best.pt").exists() else run / "best.pt"
    if kind == "last":
        return run / "last.pt"
    if kind == "rollout_best":
        chosen = read_json(run / "sim_val/selection.json")["rollout_best"]
        path = run / f"ckpt_epoch_{chosen['epoch']:03d}.pt"
        if file_digest(path) != chosen["checkpoint_sha256"]:
            raise ValueError("Selected candidate weights changed after validation")
        return path
    if kind != "every" or type(epoch) is not int or epoch < 1:
        raise ValueError("A periodic checkpoint requires a positive epoch")
    return run / f"ckpt_epoch_{epoch:03d}.pt"
