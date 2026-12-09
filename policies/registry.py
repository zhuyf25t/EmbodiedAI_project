"""Policies available in the local training and evaluation entry points."""
from policies.act.policy import ACT, ModelConfig

POLICIES = {"act": (ModelConfig, ACT)}


def policy_classes(name):
    if name not in POLICIES:
        raise ValueError(f"Unsupported policy {name!r}. Available: {', '.join(POLICIES)}")
    return POLICIES[name]
