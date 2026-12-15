"""Build a standalone policy folder from explicitly chosen real inference checkpoints."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
import yaml

from demos.real_protocol import TASKS
from training.checkpoint import load_policy
from training.files import atomic_json, file_digest
from .checks import check_real

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/real/deployment.yaml"


def export(experiment, out, config=CONFIG, tasks=TASKS):
    choices = yaml.safe_load(config.read_text(encoding="utf8"))
    if out.exists():
        raise FileExistsError(f"Use a new submission folder: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".export-") as tmp:
        bundle = Path(tmp) / "submission"
        (bundle / "weights").mkdir(parents=True)
        records = {}
        for task in tasks:
            item = choices[task]
            policy = item["policy"]
            source = Path("output") / policy / experiment / task / item["checkpoint"]
            path = bundle / "weights" / f"{task}.pt"
            shutil.copyfile(source, path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            check_real(saved, task)
            p = saved["protocol"]
            if p["policy_type"] != policy:
                raise ValueError(f"Unexpected policy for {task}")
            load_policy(saved, torch.device("cpu"))
            records[task] = dict(policy=policy, checkpoint=item["checkpoint"], epoch=saved["epoch"],
                                 sha256=file_digest(path), manifest_sha256=p["manifest_sha256"])
            del saved
        files = ["contracts.py", "demos/__init__.py", "demos/images.py", "demos/real_protocol.py",
                 "training/__init__.py", "training/checkpoint.py", "training/files.py",
                 "deployment/__init__.py", "deployment/checks.py", "deployment/observation.py",
                 "deployment/runtime.py"]
        files.extend(path.relative_to(ROOT) for path in (ROOT / "policies").rglob("*.py"))
        for name in files:
            dest = bundle / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, dest)
        shutil.copyfile(ROOT / "deployment/dummy_eval.py", bundle / "dummy_eval.py")
        atomic_json(bundle / "deployment.json", dict(experiment=experiment, tasks=records))
        (bundle / "requirements.txt").write_text("torch==2.10.0\ntorchvision==0.25.0\nnumpy==2.2.6\nPillow==11.3.0\n")
        (bundle / "README.md").write_text(
            "Track 1 V2 · normalized only\n\nTasks — " + ", ".join(records) +
            "\n\nKeep this directory intact. Install compatible PyTorch and the V2 console dependencies. "
            "Select dummy_eval.py with normalized enabled. Test --simulate --operation check before run. "
            "Use --recordings pointing to run02/source/eai for Stack and Sort.\n", encoding="utf8")
        bundle.rename(out)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    print(export(args.experiment, args.out, args.config, args.tasks))


if __name__ == "__main__":
    main()
