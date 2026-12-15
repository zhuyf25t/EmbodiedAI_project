import random

from contracts import CAMERAS, DUAL_CAMERAS, DUAL_JOINT_NAMES, JOINT_NAMES, SCENE_VERSION
from training.files import file_digest, read_json
from .real_protocol import FORMAT, REAL, real_sensors, require_real


def sensors(task):
    if task == "sort":
        return DUAL_CAMERAS, DUAL_JOINT_NAMES
    if task in ("lift", "stack"):
        return CAMERAS, JOINT_NAMES
    raise ValueError(f"Unknown task: {task}")


def snapshot(batch, task):
    manifest = read_json(batch / "manifest.json")
    if manifest.get("format") == FORMAT:
        require_real(manifest)
        cameras, joints = real_sensors(task)
        spec = manifest["tasks"][task]
        if tuple(spec["cameras"]) != cameras or tuple(spec["joint_names"]) != joints:
            raise ValueError(f"Incompatible sensors in {task}")
        records = spec["episodes"]
        if [r["episode_index"] for r in records] != list(range(len(records))):
            raise ValueError("Invalid real episode numbering")
        return _partition([r for r in records if not r["excluded"]], "episode_index",
                          batch=manifest["name"], task=task, **REAL,
                          manifest_sha256=file_digest(batch / "manifest.json"))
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
    return _partition(records, "seed", batch=manifest["name"], task=task, scene_version=SCENE_VERSION)


def _partition(records, key, **metadata):
    if len(records) < 2:
        raise ValueError(f"{metadata['task']} needs at least two exported episodes for a held-out split")
    records.sort(key=lambda r: r[key])
    # Cover earlier and later collection seeds even when the guide or effort evolves.
    rng = random.Random(42)
    count = max(1, round(.2 * len(records)))
    held_out = set()
    for i in range(count):
        group = records[i * len(records) // count : (i + 1) * len(records) // count]
        held_out.add(rng.choice(group)[key])
    return dict(**metadata, train=[r for r in records if r[key] not in held_out],
                validation=[r for r in records if r[key] in held_out])
