"""Conditional Transformer over a whole noisy action chunk for DP and flow matching."""
from dataclasses import dataclass

import torch
from torch import nn

from policies.base import Policy
from policies.encoder import camera_backbone, camera_tokens, history_tokens, sine_1d


@dataclass(frozen=True)
class ChunkConfig:
    state_dim: int = 6
    cameras: tuple = ("wrist", "front")
    image_hw: tuple = (240, 320)
    chunk_size: int = 32
    n_obs_steps: int = 2
    hidden_dim: int = 256
    nheads: int = 8
    dim_feedforward: int = 1024
    decoder_layers: int = 4
    dropout: float = 0.1
    inference_steps: int = 10

    def __post_init__(self):
        if min(self.n_obs_steps, self.chunk_size, self.inference_steps, self.decoder_layers,
               self.hidden_dim, self.nheads, self.state_dim) < 1:
            raise ValueError("Policy dimensions and inference_steps must be positive")
        if self.hidden_dim % 4 or self.hidden_dim % self.nheads:
            raise ValueError("hidden_dim must be divisible by 4 and nheads")


class ChunkPolicy(Policy):
    samples_action_noise = True
    selection_rule = "lowest held-out EMA MSE, earliest epoch on tie"

    def __init__(self, cfg, *, pretrained):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.backbone = camera_backbone(pretrained)
        self.visual = nn.Conv2d(512, d, 1)
        self.state = nn.Linear(cfg.state_dim, d)
        self.camera_pos = nn.Embedding(len(cfg.cameras), d)
        self.action = nn.Linear(cfg.state_dim, d)
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(
            d, cfg.nheads, cfg.dim_feedforward, cfg.dropout, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(cfg.decoder_layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.state_dim))
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 1, 3, 1, 1))
        self.register_buffer("action_pos", sine_1d(torch.arange(cfg.chunk_size), d), persistent=False)

    def observation(self, images, state, obs_pad):
        cfg = self.cfg
        b, n, joints = state.shape
        cams, d = len(cfg.cameras), cfg.hidden_dim
        if ((n, joints) != (cfg.n_obs_steps, cfg.state_dim)
                or images.shape != (b, n, cams, 3, *cfg.image_hw)):
            raise ValueError("Observation shape disagrees with the policy configuration")
        visual, image_pos = camera_tokens(images, self.rgb_mean, self.rgb_std, self.backbone,
                                          self.visual, self.camera_pos.weight)
        tokens, positions, mask = history_tokens(self.state(state), visual, image_pos,
                                                 obs_pad, state.new_zeros(1, d))
        return tokens + positions, mask

    def field(self, chunk, time, context, pad=None):
        memory, mask = context
        time_token = self.time(sine_1d(time * 1000, self.cfg.hidden_dim))
        hidden = self.action(chunk) + self.action_pos + time_token[:, None]
        for layer in self.layers:
            hidden = layer(hidden, memory, tgt_key_padding_mask=pad, memory_key_padding_mask=mask)
        return self.head(hidden)

    def compute_loss(self, batch, *, generator=None):
        labels, pad = batch["action"], batch["pad"]
        labels = labels.masked_fill(pad.unsqueeze(-1), 0)
        noise = torch.randn(labels.shape, device=labels.device, dtype=labels.dtype, generator=generator)
        noisy, time, target = self.training_path(labels, noise, generator)
        context = self.observation(batch["images"], batch["state"], batch["obs_pad"])
        error = self.field(noisy, time, context, pad) - target
        mse = error.square().masked_fill(pad.unsqueeze(-1), 0).sum() / self.metric_weights(batch)["mse"]
        return dict(mse=mse, loss=mse)

    def predict_chunk(self, obs):
        state = (obs["state"] - self.state_mean) / self.state_std
        context = self.observation(obs["images"], state, obs.get("obs_pad"))
        noise = obs.get("action_noise")
        if noise is None:
            noise = torch.randn((len(state), self.cfg.chunk_size, self.cfg.state_dim),
                                device=state.device, dtype=state.dtype)
        return self.sample(noise, context) * self.action_std + self.action_mean

    def optimizer_groups(self, schedule):
        return [
            {"params": self.backbone.parameters(), "lr": schedule["backbone_lr"]},
            {"params": [p for n, p in self.named_parameters() if not n.startswith("backbone.")],
             "lr": schedule["lr"]},
        ]

    def protocol(self):
        return dict(policy_type=self.policy_type, preprocessing="standard", n_obs_steps=self.cfg.n_obs_steps,
                    chunk_size=self.cfg.chunk_size, cameras=list(self.cfg.cameras),
                    inference_steps=self.cfg.inference_steps, sampler=self.sampler)

    def metric_weights(self, batch):
        return {"mse": (~batch["pad"]).sum() * self.cfg.state_dim}

    def validation_loss(self, components):
        return components["mse"]
