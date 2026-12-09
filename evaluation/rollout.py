"""Evaluate a full-frame imitation policy and record each closed-loop episode."""
import argparse
import hashlib
from pathlib import Path
from tempfile import mkdtemp


from .runner import SimPool
from .metrics import summary
from training.files import atomic_json
from collection.batch import batch_name
from training.checkpoint import load_policy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="Training experiment name, e.g. run01")
    parser.add_argument("--task", choices=("lift", "stack", "sort"))
    parser.add_argument("--seed", type=int, default=1000, help="First test seed (default 1000)")
    parser.add_argument("--max-ticks", type=int, help="Override the scene's evaluation deadline, in control ticks")
    parser.add_argument("--episodes", type=int, default=100, help="Number of test seeds (default 100)")
    parser.add_argument("--threads", "--workers", dest="workers", type=int, default=10,
                        help="Parallel simulation processes (default 10)")
    # Compatibility with the original Lift-only command that accepted a file and output path.
    parser.add_argument("--checkpoint", type=Path, help="Load an explicit full-frame policy checkpoint")
    parser.add_argument("--video", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.max_ticks is not None and args.max_ticks < 1:
        parser.error("--max-ticks must be positive")
    if min(args.workers, args.episodes) < 1 or args.seed < 0:
        parser.error("Expected a nonnegative start seed and positive episode and worker counts")
    if args.checkpoint is None:
        if not args.out or not args.task:
            parser.error("--out and --task are required")
        try:
            batch_name(args.out)
        except ValueError as error:
            parser.error(str(error))
    return args


def evaluate(args):
    if args.checkpoint is None:
        checkpoint = Path("output/act") / args.out / args.task / "best.pt"
        base = Path("output/eval") / args.out / args.task
    else:
        checkpoint = args.checkpoint
        base = Path(args.out) if args.out else Path("output/eval") / (args.task or "lift")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing ACT checkpoint: {checkpoint}")

    import torch
    from scene.tasks import TASKS

    # Read the hash and the parameters from the same open file if training publishes a new best.
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    task = args.task or saved["protocol"]["task"]
    seeds = range(args.seed, args.seed + args.episodes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_policy(saved, task, seeds, device)
    cfg = model.cfg
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(dir=base, prefix=f"seeds-{seeds[0]}-{seeds[-1]}-"))
    workers = min(args.workers, len(seeds))
    horizon = saved["protocol"]["execution_horizon"]
    print(f"{task} | {checkpoint} | {device} | {workers} workers | {directory}", flush=True)
    max_ticks = args.max_ticks or TASKS[task].max_steps
    with SimPool(workers, cfg.image_hw, task, directory, n_obs_steps=cfg.n_obs_steps, max_ticks=max_ticks) as pool:
        episodes = pool.evaluate(model, seeds, device, horizon)
    report = summary(episodes, max_ticks=max_ticks)
    report.update(task=task, seed_start=seeds[0], seed_end=seeds[-1], workers=workers,
                  epoch=saved["epoch"], checkpoint_sha256=digest, protocol=saved["protocol"],
                  max_ticks=max_ticks, videos=[e["video"] for e in episodes])
    atomic_json(directory / "summary.json", report)
    print(f"{directory}: {report['successes']}/{report['total']} = {report['success_rate']:.1%}", flush=True)
    return directory


def main():
    args = parse_args()
    try:
        evaluate(args)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
