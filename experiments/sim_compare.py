"""Train one policy and evaluate its periodic checkpoints on independent simulation seeds."""
import argparse
from pathlib import Path

from evaluation.protocol import PROTOCOLS, independent, read_protocol
from evaluation.select import select
from evaluation.sweep import assess
from training.train import parse_args
from training.trainer import train


def main():
    import torch
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--val-protocol", type=Path, default=PROTOCOLS / "sim_val.yaml")
    options, remaining = parser.parse_known_args()
    args = parse_args(remaining)
    device = torch.device(args.device)
    protocol = read_protocol(options.val_protocol)
    independent(protocol, read_protocol(PROTOCOLS / "sim_test.yaml"))
    run = Path("output") / args.policy / args.out / args.task

    def on_checkpoint(path, epoch, info):
        report = assess(path, info["task"], protocol, device)
        if report["epoch"] != epoch or report["val_loss"] != info["validation"]["loss"]:
            raise ValueError("Checkpoint metadata disagree with epoch metrics")

    train(args, device, on_checkpoint)
    if "every" in args.recipe["checkpoints"]["keep"]:
        select(run)


if __name__ == "__main__":
    main()
