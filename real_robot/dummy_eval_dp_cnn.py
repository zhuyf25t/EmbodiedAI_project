"""GUI switcher entrypoint for the DP-CNN backup set (dp_cnn)."""
from dataclasses import dataclass
from pathlib import Path
import sys

BUNDLE_DIR = Path(__file__).resolve().parent
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))

import dummy_eval as _base


@dataclass
class DummyPolicyConfig(_base.DummyPolicyConfig):
    policy_type: str = "single_arm"
    policy_set: str | None = "dp_cnn"


DummyPolicy = _base.DummyPolicy
