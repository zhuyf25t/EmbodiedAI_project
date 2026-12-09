"""Episode outcomes and paired comparisons on the same task, horizon and seeds."""
import argparse
import json

from training.files import read_json


def summary(episodes, *, max_ticks=None):
    wins = sum(e["success"] for e in episodes)
    report = dict(successes=wins, total=len(episodes), success_rate=wins / len(episodes),
                  episodes=[{k: v for k, v in e.items() if k != "trace"} for e in episodes])
    if max_ticks is not None:
        counts = {}
        for row in episodes:
            if row["success"]:
                tick = row["ticks"]
                counts[tick] = counts.get(tick, 0) + 1
        cumulative = 0
        curve = []
        for tick in sorted({0, max_ticks, *counts}):
            cumulative += counts.get(tick, 0)
            curve.append(dict(ticks=tick, successes=cumulative, rate=cumulative / len(episodes)))
        report["success_by_tick"] = curve
    return report


def save_success_plot(report, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    curve = report["success_by_tick"]
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    ax.step([row["ticks"] for row in curve], [row["rate"] for row in curve],
            where="post", linewidth=2)
    ax.set(xlim=(0, report["max_ticks"]), ylim=(0, 1.02), xlabel="Control tick",
           ylabel="Cumulative success rate",
           title=f"{report['task']} / {report['policy'].upper()}   ({report['successes']}/{report['total']})")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.25)
    fig.savefig(path, dpi=160)


def paired(first, second):
    for key in ("task", "max_ticks"):
        if first[key] != second[key]:
            raise ValueError(f"Cannot compare different {key}")
    left, right = ({r["seed"]: r for r in s["episodes"]} for s in (first, second))
    if left.keys() != right.keys() or len(left) != len(first["episodes"]) or len(right) != len(second["episodes"]):
        raise ValueError("Comparison requires the same unique seeds")
    return [dict(seed=seed, a_success=left[seed]["success"], b_success=right[seed]["success"],
                 a_ticks=left[seed]["ticks"], b_ticks=right[seed]["ticks"]) for seed in sorted(left)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="First summary.json")
    parser.add_argument("second", help="Second summary.json")
    args = parser.parse_args()
    print(json.dumps(paired(read_json(args.first), read_json(args.second)), indent=2))
