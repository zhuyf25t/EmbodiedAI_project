"""Train on VISTA simulations or normalized LeRobot demonstrations."""
import argparse
from pathlib import Path

import yaml

from collection.batch import batch_name
from demos.dataset import batch_path, is_real
from .files import read_json
from .trainer import train
from policies.registry import POLICIES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Override configs/<policy>.yaml")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--obs-steps", type=int, help="Override the number of adjacent observation ticks")
    parser.add_argument("--no-pretrained", action="store_true", help="Use random visual weights for offline checks")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="act")
    parser.add_argument("--split-from", type=Path, help="Use the episode membership in an earlier training_data.json")
    parser.add_argument("--out", required=True, type=batch_name, help="Experiment name under output/<policy>/")
    parser.add_argument("--task", required=True, choices=("lift", "stack", "sort"))
    parser.add_argument("--data", type=Path, help="Override the input batch (default: data/<out>)")
    parser.add_argument("--epochs", type=int, help="Total epoch target, including on resume (from recipe)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2, help="HDF5/image loader processes per split")
    parser.add_argument("--resume", action="store_true", help="Continue the saved split and weights")
    early, _ = parser.parse_known_args(argv)
    configs = Path(__file__).resolve().parents[1] / "configs"
    manifest = batch_path(early.data or Path("data") / early.out, early.task) / "manifest.json"
    if early.config is None and manifest.is_file() and is_real(read_json(manifest)):
        configs = configs / "real"
    config_path = early.config or configs / f"{early.policy}.yaml"
    previous = Path("output") / early.policy / early.out / early.task / "recipe.json"
    if early.resume and early.config is None and previous.is_file():
        config_path = previous
    if config_path.suffix == ".json":
        recipe = read_json(config_path)
    else:
        recipe = yaml.safe_load(config_path.read_text(encoding="utf8"))
    if recipe.get("policy_type", early.policy) != early.policy:
        parser.error("Configuration and requested policy disagree")
    parser.set_defaults(**{k: recipe["training"][k] for k in ("epochs", "batch_size", "workers")})
    args = parser.parse_args(argv)
    if args.obs_steps is not None:
        if args.obs_steps < 1:
            parser.error("--obs-steps must be positive")
        recipe["model"]["n_obs_steps"] = args.obs_steps
    args.recipe = recipe
    args.config = config_path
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
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA training requires a CUDA GPU and CUDA-enabled PyTorch.")
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
