"""Generate source tables and figures as each task/policy training run completes."""
import argparse
import csv
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from training.files import atomic_json, read_json

POLICIES = ("act", "diffusion_cnn", "diffusion_transformer")
COLORS = {"act": "#2d61a5", "diffusion_cnn": "#c26314", "diffusion_transformer": "#14795f"}


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _policy_report(out, task, policy):
    run = Path("output") / policy / out / task
    base = Path("output/eval") / out / "reports" / task
    base.mkdir(parents=True, exist_ok=True)
    runtime = read_json(run / "runtime.json")
    recipe = read_json(run / "recipe.json")
    if runtime["epoch"] != recipe["training"]["epochs"]:
        raise ValueError("Training has not reached the target epoch")
    chosen = read_json(run / "sim_val/selection.json")["rollout_best"]
    val = [read_json(p) for p in sorted((run/"sim_val").glob("epoch_*.json"))]
    epochs = [read_json(p) for p in sorted(run.glob("epoch_*.json"))]
    sampled = {r["epoch"]:r for r in val}
    interval = recipe["checkpoints"]["every"]
    if set(sampled) != {i for i in range(1,runtime["epoch"]+1) if i % interval == 0 or i == runtime["epoch"]}:
        raise ValueError("Incomplete validation checkpoint sequence")
    if [e["epoch"] for e in epochs] != list(range(1,runtime["epoch"]+1)):
        raise ValueError("Incomplete epoch records")
    curve = []
    for e in epochs:
        test = sampled.get(e["epoch"], {})
        curve.append(dict(epoch=e["epoch"], train_loss=e["training"]["loss"], val_loss=e["validation"]["loss"],
                          successes=test.get("successes"), total=test.get("total"), success_rate=test.get("success_rate"),
                          train_seconds=e["train_seconds"], val_seconds=e["validation_seconds"],
                          sim_seconds=test.get("rollout_wall_seconds"), peak_cuda_bytes=e["peak_cuda_allocated_bytes"]))
    write_csv(base/f"{policy}.csv",curve)
    fig=Figure(figsize=(9,3.8),layout="constrained")
    left,right=fig.subplots(1,2)
    left.plot([r["epoch"] for r in val],[r["success_rate"] for r in val],"o-",color=COLORS[policy])
    left.set(xlabel="Epoch",ylabel="Validation success",ylim=(0,1.02))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    right.plot([e["epoch"] for e in curve],[e["train_loss"] for e in curve],label="Training",color="#808080")
    weights = "EMA" if recipe["training"].get("ema_decay") is not None else "online"
    right.plot([e["epoch"] for e in curve],[e["val_loss"] for e in curve],label=f"Validation ({weights})",color=COLORS[policy])
    right.set(xlabel="Epoch",ylabel="Loss")
    right.legend()
    fig.suptitle(f"{task.title()} / {policy}  |  {val[0]['total']} validation episodes per checkpoint")
    fig.savefig(base/f"{policy}.png",dpi=150)
    win = sampled[chosen["epoch"]]
    row = dict(task=task, policy=policy, best_loss_epoch=runtime["best_epoch"], best_loss=runtime["best_score"],
               rollout_best_epoch=chosen["epoch"], successes=win["successes"], total=win["total"],
               success_rate=win["success_rate"], mean_success_ticks=win["mean_success_ticks"],
               train_seconds=runtime["timing"]["train_seconds"], offline_val_seconds=runtime["timing"]["validation_seconds"],
               sim_val_seconds=sum(r["rollout_wall_seconds"] for r in val), wall_seconds=runtime["timing"]["wall_seconds"])
    atomic_json(base/f"{policy}.json",row)
    return row


def report(out, task, policy):
    """Summarize finished runs even if other policies are absent or still training."""
    base = Path("output/eval") / out / "reports" / task
    runs = {}
    stats = {}
    reference = None
    for name in POLICIES:
        folder = Path("output") / name / out / task
        if name != policy:
            if not all((folder / f).is_file() for f in ("recipe.json", "runtime.json", "sim_val/selection.json")):
                continue
            if read_json(folder / "runtime.json")["epoch"] != read_json(folder / "recipe.json")["training"]["epochs"]:
                continue
        split = read_json(folder / "training_data.json")
        membership = (split["train"], split["validation"])
        if reference is not None and membership != reference:
            raise ValueError("Task policies used different training data")
        reference = membership
        mode = read_json(folder / "recipe.json")["model"].get("normalization", "zscore")
        if mode in stats and stats[mode] != split["stats"]:
            raise ValueError(f"Task policies used different {mode} normalization statistics")
        stats[mode] = split["stats"]
        runs[name] = _policy_report(out, task, name)

    write_csv(base / "summary.csv", list(runs.values()))
    for key, label in (("success_rate", "Validation success"), ("val_loss", "Validation loss (algorithm-specific)")):
        fig = Figure(figsize=(7, 4), layout="constrained")
        ax = fig.subplots()
        for name in runs:
            with (base / f"{name}.csv").open(encoding="utf8") as stream:
                points = [r for r in csv.DictReader(stream) if r[key]]
            ax.plot([int(r["epoch"]) for r in points], [float(r[key]) for r in points],
                    label=name, color=COLORS[name])
        if key == "success_rate":
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=task.title(), xlabel="Epoch", ylabel=label)
        ax.legend()
        fig.savefig(base / f"{key}.png", dpi=150)
    return runs[policy]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--task",required=True)
    parser.add_argument("--policy",choices=POLICIES,required=True)
    args=parser.parse_args()
    print(report(args.out,args.task,args.policy))
