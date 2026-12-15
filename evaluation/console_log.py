"""Summarize V2 run timing separately for fresh chunks and queued actions."""
import argparse
import json
from pathlib import Path

import numpy as np


def percentiles(values):
    if not len(values):
        return None
    return dict(count=len(values), p50_ms=round(float(np.median(values)*1000), 3),
                p95_ms=round(float(np.percentile(values, 95)*1000), 3))


def summarize_run(start, events, horizon):
    latencies = [e["seconds"] for e in events if e["event"] == "policy_targets"]
    sent = [e["time"] for e in events if e["event"] == "command_sent" and e["arm"] == "right_arm"]
    age = [max(e["seconds"].values()) for e in events if e["event"] == "camera_age" and e["seconds"]]
    limited = sum(any(not np.allclose(v["raw"], v["limited"], atol=1e-4, rtol=0)
                      for v in e["arms"].values()) for e in events if e["event"] == "policy_targets")
    duration = sent[-1] - sent[0] if len(sent) >= 2 else 0
    return dict(task=start["task"], simulated=start["simulated"], units=start["joint_units"],
                horizon=horizon, commands_right=len(sent), limited_steps=limited,
                effective_hz=round((len(sent)-1)/duration, 3) if duration > 0 else None,
                query=percentiles(latencies[::horizon]),
                queued=percentiles([s for i, s in enumerate(latencies) if i % horizon]),
                command_interval=percentiles(np.diff(sent)), oldest_camera=percentiles(age))


def runs(path, horizon):
    if horizon < 1:
        raise ValueError("Execution horizon must be positive")
    start, events = None, []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "operation_started":
                start = row if row["operation"] == "run" else None
                events = []
            elif start is not None:
                if row["event"] == "operation_finished" and row["operation"] == "run":
                    yield summarize_run(start, events, horizon)
                    start = None
                else:
                    events.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--horizon", type=int, default=8, help="Rows returned per call by this export")
    args = parser.parse_args()
    reports = list(runs(args.path, args.horizon))
    if not reports:
        raise SystemExit("No completed run in this log")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
