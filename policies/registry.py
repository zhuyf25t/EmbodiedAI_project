"""Policies available in the local training and evaluation entry points."""
from policies.act import ACT, ModelConfig
from policies.diffusion import DiffusionConfig, DiffusionPolicy
from policies.flow_matching import FlowMatchingPolicy
from policies.generative import ChunkConfig

POLICIES = {
    "act": (ModelConfig, ACT),
    "diffusion": (DiffusionConfig, DiffusionPolicy),
    "flow_matching": (ChunkConfig, FlowMatchingPolicy),
}


def policy_classes(name):
    if name not in POLICIES:
        raise ValueError(f"Unsupported policy {name!r}. Available: {', '.join(POLICIES)}")
    return POLICIES[name]
