"""Dispatch by manifest, independent of folder name and requested model."""
from pathlib import Path

from contracts import SCENE_VERSION
from training.files import read_json
from .real_protocol import FORMAT, require_real
from .split import snapshot


def batch_path(batch, task):
    batch = Path(batch)
    if batch.parent == Path(".") and not (batch / "manifest.json").is_file():
        batch = Path("data") / batch
    if batch.name == task and not (batch / "manifest.json").is_file():
        batch = batch.parent
    return batch


def is_real(manifest):
    if manifest.get("format") == FORMAT:
        require_real(manifest)
        return True
    if (manifest.get("format") != "vista-batch-v1" or manifest.get("scene_version") != SCENE_VERSION
            or manifest.get("domain", "sim") != "sim"):
        raise ValueError("Unknown demonstration domain or version")
    return False


def reuse_split(batch, task, original):
    current = snapshot(batch, task)
    key = "episode_index" if current.get("domain") == "real" else "seed"
    for field in current.keys() - {"train", "validation"}:
        if original.get(field) != current[field]:
            raise ValueError(f"Incompatible split field: {field}")
    def ordered(split):
        return sorted(split["train"] + split["validation"], key=lambda r: r[key])
    if not original["train"] or not original["validation"] or ordered(original) != ordered(current):
        raise ValueError("Requested split does not match the exported episodes")
    return {k: original[k] for k in current}


def datasets(batch, task, cfg, *, frozen=None):
    manifest = read_json(batch / "manifest.json")
    split = frozen if frozen is not None else snapshot(batch, task)
    options = {}
    if is_real(manifest):
        from .real_hdf5 import RealDemonstrations as Demonstrations, prepare_videos
        if frozen is not None:
            reuse_split(batch, task, frozen)
        options["cached"] = prepare_videos(batch, task, split["train"] + split["validation"], cfg)
    else:
        from .vista_hdf5 import Demonstrations
        if (split.get("domain", "sim") != "sim" or split["task"] != task
                or split.get("scene_version") != SCENE_VERSION):
            raise ValueError("Frozen snapshot has incompatible task or scene version")
        seeds = [r["seed"] for r in split["train"] + split["validation"]]
        if len(seeds) != len(set(seeds)):
            raise ValueError("Duplicate seed in frozen episode split")
    train = Demonstrations(batch, task, split["train"], cfg, stats=split.get("stats"), **options)
    validation = Demonstrations(batch, task, split["validation"], cfg, stats=train.stats, **options)
    return {**split, "stats": train.stats}, train, validation
