"""Compare production CPU rollouts with the pre-refactor Git revision on three tasks."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch

from policies.act.policy import ACT, ModelConfig

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "output/success/run01-220-fresh50"


def evaluate(code, checkpoint, destination, max_ticks):
    env = {**os.environ, "PYTHONPATH": str(code), "CUDA_VISIBLE_DEVICES": "",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    command = [sys.executable, "-m", "evaluation.rollout", "--checkpoint", str(checkpoint),
               "--out", str(destination), "--seed", "1000", "--episodes", "3", "--threads", "1"]
    if code == ROOT:
        command.extend(["--max-ticks", str(max_ticks)])
    subprocess.run(command,
                   cwd=code, env=env, check=True)
    folder, = destination.iterdir()
    traces = {}
    for file in sorted(folder.glob("seed-*.json")):
        row = json.loads(file.read_text("utf8"))
        payload = json.dumps(row["trace"], sort_keys=True).encode()
        traces[row["seed"]] = (row["reason"], row["ticks"], hashlib.sha256(payload).hexdigest())
    if set(traces) != {1000, 1001, 1002}:
        raise ValueError("Missing seed traces")
    return traces


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        old = scratch / "old"
        archive = subprocess.check_output(["git", "archive", "--format=zip", "9fcaf32"], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as src:
            src.extractall(old)
        for task in ("lift", "stack", "sort"):
            weights = CASES / task / "best.pt"
            if task == "stack":
                # Use only the schema and dataset statistics, with fresh standard weights.
                saved = torch.load(weights, map_location="cpu", weights_only=True)
                torch.manual_seed(42)
                saved["model"] = ACT(ModelConfig(**saved["config"]), pretrained=False).state_dict()
                saved["preprocessing"] = "standard"
                weights = scratch / "untrained-stack.pt"
                torch.save(saved, weights)
                del saved
            historical_limit = 120 if task == "lift" else 300
            before = evaluate(old, weights, scratch / (task + "-before"), historical_limit)
            after = evaluate(ROOT, weights, scratch / (task + "-after"), historical_limit)
            if before != after:
                raise ValueError(f"{task}: different rollout traces: {before} vs {after}")
            print(f"{task}: matched {before}", flush=True)


if __name__ == "__main__":
    main()
