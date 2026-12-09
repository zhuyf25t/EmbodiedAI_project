"""Train an imitation policy on successful VISTA demonstrations."""
import argparse
from pathlib import Path

import yaml

from collection.batch import batch_name
from .trainer import train
from policies.registry import POLICIES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/act.yaml")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="act")
    parser.add_argument("--split-from", type=Path, help="Use the episode membership in an earlier training_data.json")
    parser.add_argument("--out", required=True, type=batch_name, help="Experiment name under output/act/")
    parser.add_argument("--task", required=True, choices=("lift", "stack", "sort"))
    parser.add_argument("--data", type=Path, help="Override the input batch (default: data/<out>)")
    parser.add_argument("--epochs", type=int, default=100, help="Total epoch target, including on resume")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2, help="HDF5/image loader processes per split")
    parser.add_argument("--resume", action="store_true", help="Continue the saved split and weights")
    early, _ = parser.parse_known_args(argv)
    recipe = yaml.safe_load(early.config.read_text(encoding="utf8"))
    parser.set_defaults(**{k: recipe["training"][k] for k in ("epochs", "batch_size", "workers")})
    args = parser.parse_args(argv)
    args.recipe = recipe
    if args.resume and args.split_from:
        parser.error("--resume uses its own saved split")
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive; workers must be nonnegative")
    if args.data is None:
        args.data = Path("data") / args.out
    return args


def main():
    args = parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("ACT training requires a CUDA GPU and CUDA-enabled PyTorch.")
    train(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
