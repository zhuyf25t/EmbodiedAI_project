"""Common training and deployment contract for CNN action policies."""
from abc import abstractmethod
from dataclasses import dataclass

import torch

from policies.base import Policy
from policies.backbones.obs_encoder import ObservationEncoder
from policies.backbones.unet1d import ConditionalUnet1D


@dataclass(frozen=True)
class ChunkConfig:
    state_dim: int = 6
    cameras: tuple = ("wrist", "front")
    image_hw: tuple = (240,320)
    crop_hw: tuple = (216,288)
    chunk_size: int = 32
    n_obs_steps: int = 1
    pad_mode: str = "replicate"
    normalization: str = "minmax"
    down_dims: tuple = (256,512,1024)
    kernel_size: int = 5
    n_groups: int = 8
    time_embed_dim: int = 128
    keypoints: int = 32
    inference_steps: int = 10

    def __post_init__(self):
        for k in ("cameras","image_hw","crop_hw","down_dims"):
            object.__setattr__(self,k,tuple(getattr(self,k)))
        if (min(self.n_obs_steps,self.state_dim,self.inference_steps,self.n_groups,self.keypoints) < 1
                or self.chunk_size < 4 or self.chunk_size % 4 or len(self.down_dims)!=3
                or any(c < self.n_groups or c % self.n_groups for c in self.down_dims)
                or self.kernel_size < 1 or self.kernel_size % 2 != 1
                or self.time_embed_dim < 2 or self.time_embed_dim % 2):
            raise ValueError("Invalid U-Net configuration: horizon must be divisible by 4")
        if len(self.crop_hw)!=2 or len(self.image_hw)!=2 or any(not 0 < c <= h for c,h in zip(self.crop_hw,self.image_hw)):
            raise ValueError("Crop must fit the resized image")
        if (self.pad_mode,self.normalization) != ("replicate","minmax"):
            raise ValueError("CNN policies require replicated targets and minmax normalization")


class CNNChunkPolicy(Policy):
    samples_action_noise = True
    loss_rule = "lowest held-out EMA MSE, earliest epoch on tie"

    def __init__(self, cfg, *, pretrained):
        super().__init__()
        self.cfg = cfg
        self.encoder = ObservationEncoder(cfg, pretrained)
        self.unet = ConditionalUnet1D(cfg, self.encoder.output_dim)

    @abstractmethod
    def training_path(self, actions, noise, generator):
        """Return the perturbed actions, time input and regression target."""

    @abstractmethod
    def sample(self, x, condition):
        """Generate normalized actions from initial noise and observation features."""

    def compute_loss(self, batch, *, generator=None):
        actions = batch["action"]
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype, generator=generator)
        x, step, target = self.training_path(actions, noise, generator)
        condition = self.encoder(batch["images"], batch["state"], batch.get("obs_pad"))
        mse = (self.unet(x, step, condition) - target).square().mean()
        return dict(loss=mse, mse=mse)

    def predict_chunk(self, obs):
        state = (obs["state"] - self.state_center) / self.state_scale
        condition = self.encoder(obs["images"], state, obs.get("obs_pad"))
        x = obs.get("action_noise")
        if x is None:
            x = state.new_empty(len(state), self.cfg.chunk_size, self.cfg.state_dim).normal_()
        return self.sample(x, condition) * self.action_scale + self.action_center

    def optimizer_groups(self, schedule):
        backbone = [p for cam in self.encoder.cameras for p in cam.backbone.parameters()]
        ids = {id(p) for p in backbone}
        return [dict(params=backbone, lr=schedule["backbone_lr"]),
                dict(params=[p for p in self.parameters() if id(p) not in ids],lr=schedule["lr"])]

    def protocol(self):
        return dict(policy_type=self.policy_type, preprocessing="standard", denoiser="unet1d",
                    normalization=self.cfg.normalization, pad_mode=self.cfg.pad_mode, crop_hw=list(self.cfg.crop_hw),
                    cameras=list(self.cfg.cameras), chunk_size=self.cfg.chunk_size, n_obs_steps=self.cfg.n_obs_steps,
                    inference_steps=self.cfg.inference_steps, sampler=self.sampler)

    def metric_weights(self, batch):
        return {"mse": batch["action"].numel()}

    def validation_loss(self, components):
        return components["mse"]
