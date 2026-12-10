"""Evaluate a full-frame imitation policy and record each closed-loop episode."""
import argparse
from pathlib import Path
from tempfile import mkdtemp
from .protocol import PROTOCOLS, independent, read_protocol


from .sweep import evaluate_checkpoint
from .select import checkpoint_path
from .metrics import save_success_plot
from training.files import atomic_json
from collection.batch import batch_name



def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="Training experiment name, e.g. run01")
    parser.add_argument("--archive-dir", type=Path, help="Package a named run and its training records for download")
    parser.add_argument("--task", choices=("lift", "stack", "sort"))
    from policies.registry import POLICIES
    parser.add_argument("--policy", choices=sorted(POLICIES), help="Named experiment policy (default act)")
    parser.add_argument("--policy-seed", type=int, default=42, help="Base seed for action sampling")
    parser.add_argument("--seed", type=int, default=1000, help="First test seed (default 1000)")
    parser.add_argument("--max-ticks", type=int, default=None, help="Override the task time limit")
    parser.add_argument("--episodes", type=int, default=100, help="Number of test seeds (default 100)")
    parser.add_argument("--threads", "--workers", dest="workers", type=int, default=10,
                        help="Parallel simulation processes (default 10)")
    # Compatibility with the original Lift-only command that accepted a file and output path.
    parser.add_argument("--checkpoint", type=Path, help="Load an explicit full-frame policy checkpoint")
    parser.add_argument("--video", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--video-seeds", type=int)
    parser.add_argument("--checkpoint-kind", choices=("best_loss", "last", "every", "rollout_best"), default="best_loss")
    parser.add_argument("--epoch", type=int)
    initial, _ = parser.parse_known_args(argv)
    if initial.protocol:
        protocol = read_protocol(initial.protocol)
        parser.set_defaults(seed=protocol["seed_start"], **{k: protocol[k] for k in
                            ("episodes", "workers", "max_ticks", "video_seeds", "policy_seed")})
    args = parser.parse_args(argv)
    if args.video_seeds is None:
        args.video_seeds = args.episodes
    if args.video_seeds < 0:
        parser.error("--video-seeds must be nonnegative")
    if args.archive_dir is not None and args.checkpoint is not None:
        parser.error("--archive-dir needs a named training run (--out, --task, --policy)")
    if args.max_ticks is not None and args.max_ticks < 1:
        parser.error("--max-ticks must be positive")
    if min(args.workers, args.episodes) < 1 or min(args.seed, args.policy_seed) < 0:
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
        policy = args.policy or "act"
        checkpoint = checkpoint_path(Path("output") / policy / args.out / args.task, args.checkpoint_kind, args.epoch)
        base = Path("output/eval") / args.out / args.task
    else:
        checkpoint = args.checkpoint
        base = Path(args.out) if args.out else Path("output/eval") / (args.task or "lift")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing policy checkpoint: {checkpoint}")

    protocol = dict(seed_start=args.seed, episodes=args.episodes, policy_seed=args.policy_seed, workers=args.workers,
                    max_ticks=args.max_ticks, video_seeds=args.video_seeds)
    if args.protocol:
        other = "sim_test.yaml" if args.protocol.name == "sim_val.yaml" else "sim_val.yaml"
        independent(protocol, read_protocol(PROTOCOLS / other))
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(dir=base, prefix=f"seeds-{args.seed}-{args.seed + args.episodes - 1}-"))
    report = evaluate_checkpoint(checkpoint, args.task, protocol, directory)
    if args.policy and report["policy"] != args.policy:
        raise ValueError("Checkpoint policy differs from request")
    report["checkpoint_kind"] = args.checkpoint_kind
    save_success_plot(report, directory / "success_by_tick.png")
    atomic_json(directory / "summary.json", report)
    print(f"{directory}: {report['successes']}/{report['total']} = {report['success_rate']:.1%}", flush=True)
    if args.archive_dir is not None:
        from .archive import package_run
        package_run(directory, checkpoint.parent, args.archive_dir)
    return directory


def main():
    args = parse_args()
    try:
        evaluate(args)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
