from dataclasses import dataclass
import torch
from policies.cnn_policy import CNNChunkPolicy, ChunkConfig
from .scheduler import add_noise, cosine_alpha_bar, ddim_step, inference_timesteps


@dataclass(frozen=True)
class DiffusionConfig(ChunkConfig):
    diffusion_steps: int = 100

    def __post_init__(self):
        super().__post_init__()
        if self.diffusion_steps < 2 or self.inference_steps > self.diffusion_steps:
            raise ValueError("Invalid diffusion schedule")


class DiffusionPolicy(CNNChunkPolicy):
    policy_type = "diffusion_cnn"
    sampler = "ddim_trailing"

    def __init__(self, cfg, *, pretrained):
        super().__init__(cfg, pretrained=pretrained)
        self.register_buffer("alpha_bar", cosine_alpha_bar(cfg.diffusion_steps))
        self.steps = inference_timesteps(cfg.diffusion_steps, cfg.inference_steps)

    def training_path(self, actions, noise, generator):
        k = torch.randint(self.cfg.diffusion_steps, (len(actions),), device=actions.device, generator=generator)
        return add_noise(actions, noise, self.alpha_bar[k,None,None]), k, noise

    def sample(self, x, condition):
        for i,k in enumerate(self.steps):
            eps = self.unet(x, x.new_full((len(x),),k), condition)
            prev = self.alpha_bar[self.steps[i+1]] if i+1<len(self.steps) else None
            x = ddim_step(x, eps, self.alpha_bar[k], prev)
        return x
