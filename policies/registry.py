"""Policies available in the local training and evaluation entry points."""
from policies.act import ACT, ModelConfig
from policies.diffusion_cnn import DiffusionConfig, DiffusionPolicy
from policies.flow_matching_cnn import FlowConfig, FlowMatchingPolicy

POLICIES = {
    "act": (ModelConfig, ACT),
    "diffusion_cnn": (DiffusionConfig, DiffusionPolicy),
    "flow_matching_cnn": (FlowConfig, FlowMatchingPolicy),
}


def policy_classes(name):
    if name in {"diffusion", "flow_matching"}:
        raise ValueError(f"{name}：该策略已删除。旧权重无法加载到 CNN。")
    if name not in POLICIES:
        raise ValueError(f"Unsupported policy {name!r}. Available: {', '.join(POLICIES)}")
    return POLICIES[name]
