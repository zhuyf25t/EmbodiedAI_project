"""Policies available in the local training and evaluation entry points."""
from policies.act import ACT, ModelConfig
from policies.diffusion_cnn import DiffusionConfig, DiffusionPolicy
from policies.diffusion_transformer import DiffusionTransformerConfig, DiffusionTransformerPolicy

POLICIES = {
    "act": (ModelConfig, ACT),
    "diffusion_cnn": (DiffusionConfig, DiffusionPolicy),
    "diffusion_transformer": (DiffusionTransformerConfig, DiffusionTransformerPolicy),
}


def policy_classes(name):
    if name == "diffusion":
        raise ValueError(f"{name}：该策略已删除。旧权重无法加载到 CNN。")
    if name not in POLICIES:
        raise ValueError(f"Unsupported policy {name!r}. Available: {', '.join(POLICIES)}")
    return POLICIES[name]
