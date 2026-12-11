"""Diffusion Policy with a Transformer action denoiser and shared visual conditions."""
from dataclasses import dataclass

from torch import nn

from policies.backbones.transformer1d import TransformerDenoiser
from policies.chunk_generative import ChunkConfig, ChunkGenerativePolicy
from policies.objectives.diffusion import DiffusionObjective


@dataclass(frozen=True)
class DiffusionTransformerConfig(ChunkConfig):
    time_embed_dim: int = 256
    n_layer: int = 8
    n_head: int = 4
    n_emb: int = 256
    p_drop_emb: float = 0.
    p_drop_attn: float = .3
    causal_attn: bool = True
    obs_tokens: str = "step"
    diffusion_steps: int = 100

    def __post_init__(self):
        super().__post_init__()
        if min(self.n_layer, self.n_head, self.n_emb) < 1 or self.n_emb % self.n_head:
            raise ValueError("Positive layer and head counts required, n_emb must be divisible by n_head")
        if self.time_embed_dim != self.n_emb:
            raise ValueError("time_embed_dim must equal n_emb")
        if not (0 <= self.p_drop_emb < 1 and 0 <= self.p_drop_attn < 1):
            raise ValueError("Dropout probabilities must be in [0, 1)")
        if self.diffusion_steps < 2 or self.inference_steps > self.diffusion_steps:
            raise ValueError("Invalid diffusion schedule")
        if self.obs_tokens == "camera":
            raise NotImplementedError("obs_tokens='camera' is reserved for a future per-camera ablation")
        if self.obs_tokens != "step":
            raise ValueError("Expected obs_tokens='step' or 'camera'")


class DiffusionTransformerPolicy(DiffusionObjective, ChunkGenerativePolicy):
    policy_type = "diffusion_transformer"
    denoiser_attribute = "transformer"
    denoiser_type = "transformer"

    def build_denoiser(self, cfg, obs_dim):
        return TransformerDenoiser(cfg, obs_dim)

    def optimizer_groups(self, schedule):
        backbones = [p for camera in self.encoder.cameras for p in camera.backbone.parameters()]
        backbone_ids = {id(p) for p in backbones}
        features = [p for p in self.encoder.parameters() if id(p) not in backbone_ids]
        matrices = [p for module in self.transformer.modules()
                    if isinstance(module, (nn.Linear, nn.MultiheadAttention))
                    for name, p in module.named_parameters(recurse=False) if name.endswith("weight")]
        matrix_ids = {id(p) for p in matrices}
        no_decay = [p for p in self.transformer.parameters() if id(p) not in matrix_ids]
        lr, encoder_decay = schedule["lr"], schedule["encoder_weight_decay"]
        groups = [
            dict(params=backbones, lr=schedule["backbone_lr"], weight_decay=encoder_decay),
            dict(params=features, lr=lr, weight_decay=encoder_decay),
            dict(params=matrices, lr=lr, weight_decay=schedule["weight_decay"]),
            dict(params=no_decay, lr=lr, weight_decay=0.),
        ]
        ids = [id(p) for group in groups for p in group["params"]]
        if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Optimizer groups must contain each parameter exactly once")
        return groups
