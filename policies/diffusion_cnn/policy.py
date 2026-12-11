from dataclasses import dataclass

from policies.backbones.unet1d import ConditionalUnet1D
from policies.chunk_generative import ChunkGenerativePolicy, UNetConfig
from policies.objectives.diffusion import DiffusionObjective


@dataclass(frozen=True)
class DiffusionConfig(UNetConfig):
    diffusion_steps: int = 100

    def __post_init__(self):
        super().__post_init__()
        if self.diffusion_steps < 2 or self.inference_steps > self.diffusion_steps:
            raise ValueError("Invalid diffusion schedule")


class DiffusionPolicy(DiffusionObjective, ChunkGenerativePolicy):
    policy_type = "diffusion_cnn"
    denoiser_attribute = "unet"
    denoiser_type = "unet1d"

    def build_denoiser(self, cfg, obs_dim):
        return ConditionalUnet1D(cfg, obs_dim)
