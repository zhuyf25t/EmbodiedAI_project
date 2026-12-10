from pathlib import Path
import yaml

PROTOCOLS = Path(__file__).with_name("protocols")


def read_protocol(path):
    values = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    for key, minimum in (("workers", 1), ("episodes", 1), ("policy_seed", 0), ("seed_start", 0), ("video_seeds", 0)):
        if type(values.get(key)) is not int or values[key] < minimum:
            raise ValueError(f"Invalid {key} in {path}")
    ticks = values.get("max_ticks")
    if ticks is not None and (type(ticks) is not int or ticks < 1):
        raise ValueError("max_ticks must be positive")
    return values


def seeds(protocol):
    start = protocol["seed_start"]
    return range(start, start + protocol["episodes"])


def independent(first, second):
    if set(seeds(first)).intersection(seeds(second)):
        raise ValueError("Evaluation protocols overlap")
