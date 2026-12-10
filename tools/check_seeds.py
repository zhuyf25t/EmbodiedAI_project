"""Audit every attempted seed against both independent evaluation protocols."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.protocol import PROTOCOLS, independent, read_protocol, seeds


def main():
    val, test = [read_protocol(PROTOCOLS / name) for name in ("sim_val.yaml", "sim_test.yaml")]
    independent(val, test)
    reserved = set(seeds(val)) | set(seeds(test))
    manifest = json.loads((ROOT / "data/run01/manifest.json").read_text(encoding="utf8"))
    for task, spec in manifest["tasks"].items():
        used = {int(seed) for seed, attempts in spec["episodes"].items() if attempts}
        used.update(a["seed"] for attempts in spec["episodes"].values() for a in attempts)
        print(task, min(used), max(used), len(used), "overlap", sorted(used & reserved))
        if used & reserved:
            raise ValueError("Demonstration and evaluation seeds overlap")
    for name, p in (("sim_val", val), ("sim_test", test)):
        r = seeds(p)
        print(name, r[0], r[-1], len(r))


if __name__ == "__main__":
    main()
