import random

from contracts import CAMERAS, DUAL_CAMERAS, DUAL_JOINT_NAMES, JOINT_NAMES, SCENE_VERSION
from training.files import read_json


def sensors(task):
    if task == "sort":
        return DUAL_CAMERAS, DUAL_JOINT_NAMES
    if task in ("lift", "stack"):
        return CAMERAS, JOINT_NAMES
    raise ValueError(f"Unknown task: {task}")


def snapshot(batch, task):
    manifest = read_json(batch / "manifest.json")
    cameras, _ = sensors(task)
    if (manifest.get("format") != "vista-batch-v1" or manifest["scene_version"] != SCENE_VERSION
            or task not in manifest["tasks"] or tuple(manifest["tasks"][task]["cameras"]) != cameras):
        raise ValueError(f"Incompatible batch or missing {task} at {batch}")
    records = []
    for seed, attempts in manifest["tasks"][task]["episodes"].items():
        exported = [a for a in attempts if a.get("hdf5")]
        if not exported:
            continue
        if len(exported) != 1:
            raise ValueError(f"Ambiguous demonstration for seed {seed}")
        a = exported[0]
        if a["seed"] != int(seed) or not a["success"] or a["status"] != "finished":
            raise ValueError(f"Invalid exported attempt at seed {seed}")
        records.append({k: a[k] for k in ("seed", "hdf5", "sha256", "ticks", "home_end_frame", "attempt")})
    if len(records) < 2:
        raise ValueError(f"{task} needs at least two exported episodes for a held-out split")
    records.sort(key=lambda r: r["seed"])
    # Cover earlier and later collection seeds even when the guide or effort evolves.
    rng = random.Random(42)
    count = max(1, round(.2 * len(records)))
    held_out = set()
    for i in range(count):
        group = records[i * len(records) // count : (i + 1) * len(records) // count]
        held_out.add(rng.choice(group)["seed"])
    return dict(batch=manifest["name"], task=task, scene_version=SCENE_VERSION,
                train=[r for r in records if r["seed"] not in held_out],
                validation=[r for r in records if r["seed"] in held_out])
