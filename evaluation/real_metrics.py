"""Teacher-forced diagnostics in native units. No synthetic task success label."""
import numpy as np

from demos.real_protocol import REAL, outside_range


def grip_events(target, executed):
    """First close and subsequent open across the expert midpoint per active gripper."""
    events = []
    for j in range(5, target.shape[1], 6):
        values = target[:, j]
        if np.ptp(values) < 1:
            continue
        mid = (values.min() + values.max()) / 2
        def transitions(x):
            # Most recordings start with the gripper already closed. Count crossings,
            # so the initial pose and the pre-grasp opening are not grasp events.
            above = x > mid
            indices = np.flatnonzero(above[:-1] & ~above[1:]) + 1
            if not len(indices):
                return None, None
            close = int(indices[0])
            opened = np.flatnonzero(above[close:])
            return close, close + int(opened[0]) if len(opened) else None
        expert, pred = transitions(values), transitions(executed[:, j])
        for name, ref, step in zip(("close", "open"), expert, pred):
            if ref is not None:
                events.append(dict(joint_index=j, event=name, expert_tick=ref, predicted_tick=step,
                                   delay_ms=None if step is None else (step - ref) * 1000 / REAL["fps"]))
    return events


def measure(state, target, predictions, horizon):
    """Each query has its own current state. Discard all predictions beyond the episode."""
    n, dim = state.shape
    steps = predictions.shape[1]
    starts = np.arange(0, n, horizon)
    if predictions.shape != (len(starts), steps, dim) or not np.isfinite(predictions).all():
        raise ValueError("Invalid predicted chunks")
    idx = starts[:, None] + np.arange(steps)
    valid = idx < n
    future = idx.clip(max=n-1)
    expert = target[future]
    hold = state[starts, None]
    err = np.abs(predictions - expert)
    base = np.abs(hold - expert)
    executed = predictions[:, :horizon].reshape(-1, dim)[:n]
    events = grip_events(target, executed)
    jumps = np.abs(np.diff(np.vstack((state[0], executed)), axis=0))
    moving = (np.abs(state[future[:, :horizon]] - hold).max(axis=(1, 2)) >= 1)
    row = dict(ticks=n, queries=len(starts), max_jump=float(jumps.max()),
               mean_jump=float(jumps.mean()), first_jump=float(jumps[0].max()),
               max_query_jump=float(np.abs(predictions[:, 0] - state[starts]).max()),
               expert_max_jump=float(np.abs(np.diff(np.vstack((state[0], target)), axis=0)).max()),
               out_of_range_steps=int(outside_range(executed).any(axis=1).sum()),
               events=len(events), missed_events=sum(e["delay_ms"] is None for e in events))
    joints = []
    for label, width in (("first", 1), ("executed", horizon), ("chunk", steps)):
        mask = valid & (np.arange(steps) < width)
        diff = err[mask]
        reference = base[mask]
        row[label + "_count"] = len(diff)
        row[label + "_mae"] = float(diff.mean())
        row[label + "_hold_mae"] = float(reference.mean())
        row[label + "_grip_mae"] = float(diff[:, 5::6].mean())
        joints.extend(dict(window=label, joint_index=j, count=len(diff), mae=float(diff[:, j].mean()),
                           hold_mae=float(reference[:, j].mean())) for j in range(dim))
    for name, queries in (("moving", moving), ("still", ~moving)):
        mask = valid[:, :horizon] & queries[:, None]
        row[name + "_count"] = int(mask.sum())
        for key, array in (("_mae", err), ("_hold_mae", base)):
            row[name + key] = float(array[:, :horizon][mask].mean()) if mask.any() else None
    return row, joints, events, executed


def summarize(rows, events):
    summary = dict(episode_runs=len(rows), ticks=sum(r["ticks"] for r in rows),
                   max_jump=max(r["max_jump"] for r in rows),
                   max_query_jump=max(r["max_query_jump"] for r in rows),
                   out_of_range_steps=sum(r["out_of_range_steps"] for r in rows),
                   missed_events=sum(r["missed_events"] for r in rows), events=len(events))
    timing = [abs(e["delay_ms"]) for e in events if e["delay_ms"] is not None]
    summary["event_mae_ms"] = float(np.mean(timing)) if timing else None
    for key in rows[0]:
        if key.endswith("_mae"):
            count = key.split("_")[0] + "_count"
            total = sum(r[count] for r in rows)
            summary[key] = sum((r[key] or 0) * r[count] for r in rows) / total if total else None
    return summary
