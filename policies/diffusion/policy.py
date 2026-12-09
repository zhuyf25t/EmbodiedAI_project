"""Conditional epsilon prediction with a cosine DDPM schedule and deterministic DDIM steps."""
from dataclasses import dataclass

import torch

from policies.generative import ChunkConfig, ChunkPolicy
from .scheduler import add_noise, cosine_alpha_bar, ddim_step, inference_timesteps


@dataclass(frozen=True)
class DiffusionConfig(ChunkConfig):
    diffusion_steps: int = 100

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.inference_steps <= self.diffusion_steps or self.diffusion_steps < 2:
            raise ValueError("Expected 1 <= inference_steps <= diffusion_steps and at least two noise levels")


class DiffusionPolicy(ChunkPolicy):
    policy_type = "diffusion"
    sampler = "ddim"

    def __init__(self, cfg, *, pretrained):
        super().__init__(cfg, pretrained=pretrained)
        self.register_buffer("alpha_bar", cosine_alpha_bar(cfg.diffusion_steps))
        self.steps = inference_timesteps(cfg.diffusion_steps, cfg.inference_steps)

    def training_path(self, labels, noise, generator):
        t = torch.randint(self.cfg.diffusion_steps, (len(labels),), device=labels.device, generator=generator)
        alpha = self.alpha_bar[t, None, None]
        return add_noise(labels, noise, alpha), t / (self.cfg.diffusion_steps - 1), noise

    def sample(self, chunk, context):
        for i, t in enumerate(self.steps):
            time = chunk.new_full((len(chunk),), t / (self.cfg.diffusion_steps - 1))
            eps = self.field(chunk, time, context)
            previous = self.alpha_bar[self.steps[i + 1]] if i + 1 < len(self.steps) else None
            chunk = ddim_step(chunk, eps, self.alpha_bar[t], previous)
        return chunk
