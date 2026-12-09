"""Capture or verify a small numerical baseline on the same host and software stack."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from demos.vista_hdf5 import Demonstrations
from demos.split import sensors, snapshot
from policies.act.policy import ACT, ModelConfig
from control.vista import ArmExecutor
from scene.env import TabletopEnv
from scene.tasks import TASKS

BATCH = Path("data/run01")
WEIGHTS = Path("output/success/run01-220-fresh50")
REFERENCE = Path(__file__).with_name("run01.json")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def controls(task):
    ticks = []
    def record(before, target, after, info):
        ticks.append([before.state.values, target.values, info,
                      [digest(image) for image in after.images.values()]])

    with TabletopEnv(TASKS[task]) as env:
        obs, _ = env.reset(seed=0, finish_on_success=False, limit_ticks=False)
        executor = ArmExecutor(env, obs, record)
        begin, end = executor.home()
        results = [["home", begin, end, None]]
        for name, args in [("move_by", dict(dx_mm=0, dy_mm=0, dz_mm=-30)),
                           ("close_gripper", {}), ("open_gripper", {}), ("observe", {})]:
            begin = len(ticks)
            code = executor.execute(name, args)
            results.append([name, begin, len(ticks), code])
    payload = json.dumps(ticks, sort_keys=True).encode()
    return dict(boundaries=results, trajectory_sha256=hashlib.sha256(payload).hexdigest())


def samples(task):
    split = snapshot(BATCH, task)
    cameras, joints = sensors(task)
    torch.manual_seed(42)
    saved = None
    cfg = ModelConfig(cameras=cameras, state_dim=len(joints))
    if task != "stack":
        saved = torch.load(WEIGHTS / task / "best.pt", map_location="cpu", weights_only=True)
        assert saved["preprocessing"] == "standard"
        cfg = ModelConfig(**saved["config"])
    model = ACT(cfg, pretrained=False).eval()
    if saved:
        model.load_state_dict(saved["model"])
    stats = None
    result = {}
    for group in ("train", "validation"):
        rows = split[group]
        ds = Demonstrations(BATCH, task, rows, cfg, stats=stats)
        stats = ds.stats
        ids = [0, 1, rows[0]["home_end_frame"] - 1, rows[0]["home_end_frame"],
               rows[0]["ticks"] - 1, len(ds) // 2, len(ds) - 1]
        hashed = {}
        for i in ids:
            sample = ds[i]
            rgb, state = sample["images"][0], sample["state"][0]
            chunk, pad = sample["action"], sample["pad"]
            # Dataset states are normalized by the split. The deployed policy uses
            # the checkpoint's own normalization, including for older splits.
            raw_state = state * np.float32(stats["state_std"]) + np.float32(stats["state_mean"])
            norms = saved["stats"] if saved else stats
            model.set_normalization(norms)
            with torch.inference_mode():
                physical = model.predict_chunk(dict(images=torch.from_numpy(sample["images"][None]),
                                                    state=torch.from_numpy(raw_state[None, None]),
                                                    obs_pad=torch.from_numpy(sample["obs_pad"][None])))
            hashed[i] = [digest(v) for v in (rgb, state, chunk, pad, physical.numpy())]
        result[group] = dict(seeds=[r["seed"] for r in rows], samples=hashed)
    result["stats"] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for task in ("lift", "stack", "sort"):
        report[task] = dict(controls=controls(task), data=samples(task))
        print(task, "checked", flush=True)
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    if args.capture:
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        with REFERENCE.open("x", encoding="utf8") as out:
            out.write(encoded)
    elif encoded != REFERENCE.read_text("utf8"):
        raise SystemExit("Reference mismatch")
    print("Baseline captured" if args.capture else "Exact baseline match")


if __name__ == "__main__":
    main()
