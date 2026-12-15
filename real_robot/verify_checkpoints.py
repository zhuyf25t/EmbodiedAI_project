"""Benchmark Track 1 checkpoints through the exact PolicyFileAdapter + dummy_eval.py interface."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(4)

BUNDLE_DIR = Path(__file__).resolve().parent
REAL_PIPELINE_DIR = Path("/root/autodl-tmp/eai_real/real_pipeline")
CONSOLE_SCRIPTS_DIR = Path("/root/autodl-tmp/eai_real/robot_console/scripts")

for p in (BUNDLE_DIR, REAL_PIPELINE_DIR, CONSOLE_SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import TASK_SPECS, load_task_episodes, split_episodes  # noqa: E402
from policy_adapter import PolicyFileAdapter  # noqa: E402

_EPISODE_CACHE: dict[str, list[dict]] = {}


def _get_episodes(task: str) -> list[dict]:
    if task not in _EPISODE_CACHE:
        eps, _ = load_task_episodes(task)
        _EPISODE_CACHE[task] = eps
    return _EPISODE_CACHE[task]


def _eval_episode(adapter: PolicyFileAdapter, task: str, ep: dict):
    spec = TASK_SPECS[task]
    prompt = spec["prompt"]
    length = ep["length"]
    gt_actions = ep["action"]
    states = ep["state"]
    adapter.reset(task, normalized=True)
    adapter.set_normalized_scales(
        {"left_arm": np.ones(6, dtype=np.float32), "right_arm": np.ones(6, dtype=np.float32)}
        if task == "sort"
        else {"right_arm": np.ones(6, dtype=np.float32)}
    )

    preds = []
    chunk_boundaries = []
    latencies_ms = []
    for t in range(length):
        imgs = {cam: np.transpose(ep["images"][cam][t], (1, 2, 0)) for cam in spec["cameras"]}
        if task == "sort":
            state_dict = {"left_arm": states[t, :6].copy(), "right_arm": states[t, 6:12].copy()}
        else:
            state_dict = {"right_arm": states[t, :6].copy()}
        obs = {"images": imgs, "state": state_dict, "task": {"name": task, "prompt": prompt}}
        t0 = time.perf_counter()
        act = adapter.get_action(obs, strict=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if t == 0 or dt_ms > 0.25:
            latencies_ms.append(dt_ms)
            if t > 0:
                chunk_boundaries.append(t)
        preds.append(act)

    return np.stack(preds, axis=0), gt_actions, chunk_boundaries, latencies_ms


def evaluate_set(set_name: str, ckpt_map: dict[str, str], tasks: list[str], out_dir: Path, device_mode: str = "auto"):
    os.environ["TRACK1_DEVICE"] = device_mode
    summary = {}
    for task in tasks:
        if task not in ckpt_map:
            continue
        ckpt_path = Path(ckpt_map[task])
        if not ckpt_path.is_file():
            print(f"[SKIP] {set_name}/{task}: missing {ckpt_path}")
            continue

        tmp_json = out_dir / f"_tmp_{set_name}_{task}.json"
        tmp_json.write_text(json.dumps({task: str(ckpt_path)}))
        os.environ["TRACK1_CHECKPOINTS_JSON"] = str(tmp_json)

        episodes = _get_episodes(task)
        _, val_eps = split_episodes(episodes, val_ratio=0.15, seed=42)
        saved_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        val_ids = saved_meta.get("protocol", {}).get("validation_episodes")
        if val_ids:
            val_id_set = set(val_ids)
            matched = [e for e in episodes if e["episode_index"] in val_id_set]
            if matched:
                val_eps = matched

        adapter = PolicyFileAdapter(BUNDLE_DIR / "dummy_eval.py")
        all_err, all_gt, all_pred = [], [], []
        max_step_deltas, gt_step_deltas, boundary_deltas, call_latencies = [], [], [], []
        rep_ep = None

        for idx, ep in enumerate(val_eps):
            pred, gt, boundaries, lats = _eval_episode(adapter, task, ep)
            err = pred - gt
            all_err.append(err)
            all_gt.append(gt)
            all_pred.append(pred)
            step_d = np.abs(np.diff(pred, axis=0))
            gt_d = np.abs(np.diff(gt, axis=0))
            max_step_deltas.append(float(step_d.max()))
            gt_step_deltas.append(float(gt_d.max()))
            for b in boundaries:
                boundary_deltas.append(float(np.abs(pred[b] - pred[b - 1]).mean()))
            call_latencies.extend(lats)
            if idx == 0:
                rep_ep = (ep["episode_index"], gt, pred, boundaries)

        tmp_json.unlink(missing_ok=True)
        err_cat = np.concatenate(all_err, axis=0)
        gt_cat = np.concatenate(all_gt, axis=0)
        pred_cat = np.concatenate(all_pred, axis=0)

        arm_idx = [0, 1, 2, 3, 4] if task != "sort" else [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
        grip_idx = [5] if task != "sort" else [5, 11]

        overall_mae = float(np.abs(err_cat).mean())
        overall_rmse = float(np.sqrt(np.mean(err_cat ** 2)))
        arm_mae = float(np.abs(err_cat[:, arm_idx]).mean())
        grip_mae = float(np.abs(err_cat[:, grip_idx]).mean())

        grip_accs = []
        for gi in grip_idx:
            thr = 0.5 * (np.percentile(gt_cat[:, gi], 15) + np.percentile(gt_cat[:, gi], 85))
            grip_accs.append(float(((pred_cat[:, gi] >= thr) == (gt_cat[:, gi] >= thr)).mean()))
        grip_acc = float(np.mean(grip_accs))

        # Benchmark CPU latency (threads=4, 1 warmup + 2 timed calls)
        os.environ["TRACK1_DEVICE"] = "cpu"
        cpu_adapter = PolicyFileAdapter(BUNDLE_DIR / "dummy_eval.py")
        cpu_tmp = out_dir / f"_tmp_cpu_{set_name}_{task}.json"
        cpu_tmp.write_text(json.dumps({task: str(ckpt_path)}))
        os.environ["TRACK1_CHECKPOINTS_JSON"] = str(cpu_tmp)
        cpu_adapter.reset(task, normalized=True)
        spec = TASK_SPECS[task]
        ep0 = val_eps[0]
        imgs0 = {cam: np.transpose(ep0["images"][cam][0], (1, 2, 0)) for cam in spec["cameras"]}
        st0 = (
            {"left_arm": ep0["state"][0, :6].copy(), "right_arm": ep0["state"][0, 6:12].copy()}
            if task == "sort"
            else {"right_arm": ep0["state"][0, :6].copy()}
        )
        obs0 = {"images": imgs0, "state": st0, "task": {"name": task, "prompt": spec["prompt"]}}
        cpu_lats = []
        for k in range(3):
            cpu_adapter.actions = iter(())
            t0 = time.perf_counter()
            cpu_adapter.get_action(obs0, strict=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if k > 0:
                cpu_lats.append(dt_ms)
        cpu_tmp.unlink(missing_ok=True)
        os.environ["TRACK1_DEVICE"] = device_mode

        horizon = int(saved_meta.get("protocol", {}).get("execution_horizon", 12))
        gpu_ms = float(np.median(call_latencies)) if call_latencies else 0.0
        cpu_ms = float(np.median(cpu_lats))

        summary[task] = {
            "checkpoint": str(ckpt_path),
            "epoch": int(saved_meta.get("epoch", -1)),
            "policy_type": saved_meta.get("protocol", {}).get("policy_type", saved_meta.get("policy_type")),
            "fps": saved_meta.get("protocol", {}).get("fps", 30),
            "execution_horizon": horizon,
            "val_episodes": len(val_eps),
            "overall_mae": round(overall_mae, 3),
            "overall_rmse": round(overall_rmse, 3),
            "arm_mae": round(arm_mae, 3),
            "gripper_mae": round(grip_mae, 3),
            "gripper_open_close_acc": round(grip_acc, 4),
            "max_pred_step_delta": round(float(max(max_step_deltas)), 2),
            "max_gt_step_delta": round(float(max(gt_step_deltas)), 2),
            "mean_boundary_delta": round(float(np.mean(boundary_deltas)) if boundary_deltas else 0.0, 3),
            "gpu_chunk_ms": round(gpu_ms, 2),
            "cpu_chunk_ms": round(cpu_ms, 2),
            "cpu_effective_hz": round(1000.0 * horizon / max(cpu_ms, 1e-3), 1),
        }
        print(f"[{set_name}/{task}] {json.dumps(summary[task])}", flush=True)

        if rep_ep is not None:
            ep_idx, gt, pred, boundaries = rep_ep
            joint_names = spec["joint_names"]
            ncols = 3
            nrows = int(np.ceil(len(joint_names) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), sharex=True)
            axes = np.atleast_1d(axes).ravel()
            ts = np.arange(len(gt)) / 30.0
            for j, jname in enumerate(joint_names):
                ax = axes[j]
                ax.plot(ts, gt[:, j], label="GT", linewidth=1.8, color="#1f77b4")
                ax.plot(ts, pred[:, j], label="Pred", linewidth=1.4, linestyle="--", color="#d62728")
                ax.set_title(jname, fontsize=10)
                ax.grid(alpha=0.3)
                if j == 0:
                    ax.legend(fontsize=8)
            fig.suptitle(
                f"{task.upper()} | {set_name} (ep {ep_idx}) | MAE={overall_mae:.2f} | GripAcc={grip_acc:.1%} | CPU={cpu_ms:.1f}ms",
                fontsize=12,
            )
            fig.supxlabel("Time (s @ 30 Hz)")
            fig.tight_layout()
            fig.savefig(out_dir / f"gt_vs_pred_{task}_{set_name}.png", dpi=140)
            plt.close(fig)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-json", type=Path, default=BUNDLE_DIR / "checkpoints.json")
    parser.add_argument("--set", dest="policy_set", default=None, help="Specific set name in checkpoints.json (or all)")
    parser.add_argument("--tasks", nargs="+", default=["lift", "stack", "sort"])
    parser.add_argument("--out-dir", type=Path, default=BUNDLE_DIR / "eval_reports")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(args.checkpoints_json.read_text(encoding="utf-8"))
    sets = raw["sets"] if "sets" in raw else {"custom": raw}
    if args.policy_set and args.policy_set != "all":
        sets = {args.policy_set: sets[args.policy_set]}

    all_results = {}
    for sname, smap in sets.items():
        resolved = {}
        for t, p in smap.items():
            pp = Path(p)
            resolved[t] = str(pp if pp.is_absolute() else (args.checkpoints_json.parent / pp).resolve())
        all_results[sname] = evaluate_set(sname, resolved, args.tasks, args.out_dir)

    out_json = args.out_dir / "verification_summary.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print("Saved summary to", out_json)


if __name__ == "__main__":
    main()
