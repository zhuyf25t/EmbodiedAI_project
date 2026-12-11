"""Causal action decoder with one observation token per timestep.

See the image-conditioned TransformerForDiffusion in the authors' Diffusion Policy
implementation. PyTorch boolean attention masks mark *blocked* pairs with True.
"""
import math

import torch
from torch import nn


class TransformerDenoiser(nn.Module):
    def __init__(self, cfg, obs_dim):
        super().__init__()
        if obs_dim <= 0 or obs_dim % cfg.n_obs_steps:
            raise ValueError("Observation dimensions must split evenly into timesteps")
        self.obs_steps = cfg.n_obs_steps
        self.obs_dim = obs_dim
        self.horizon = cfg.chunk_size
        self.action_dim = cfg.state_dim
        d = cfg.n_emb
        half = d // 2
        frequency = torch.exp(torch.arange(half) * (-math.log(10000.0) / max(half - 1, 1)))
        self.register_buffer("frequency", frequency, persistent=False)
        self.action_proj = nn.Linear(self.action_dim, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.horizon, d))
        self.obs_proj = nn.Linear(obs_dim // self.obs_steps, d)
        self.cond_pos_emb = nn.Parameter(torch.zeros(1, 1 + self.obs_steps, d))
        self.dropout = nn.Dropout(cfg.p_drop_emb)
        self.cond_mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.Mish(), nn.Linear(4 * d, d))
        layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=cfg.n_head, dim_feedforward=4 * d, dropout=cfg.p_drop_attn,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.n_layer)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.action_dim)

        tgt_mask = memory_mask = None
        if cfg.causal_attn:
            t = torch.arange(self.horizon)[:, None]
            tgt_mask = t < torch.arange(self.horizon)[None, :]
            # Memory index 0 is time. Observation j is visible from action j onwards.
            memory_mask = t < (torch.arange(1 + self.obs_steps)[None, :] - 1)
        self.register_buffer("tgt_mask", tgt_mask, persistent=False)
        self.register_buffer("memory_mask", memory_mask, persistent=False)
        self.apply(self._init_weights)
        nn.init.normal_(self.pos_emb, std=.02)
        nn.init.normal_(self.cond_pos_emb, std=.02)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(module.in_proj_weight, std=.02)
            nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, noisy_actions, step, observation):
        batch = noisy_actions.shape[0]
        if noisy_actions.shape != (batch, self.horizon, self.action_dim):
            raise ValueError("Expected one complete noisy action chunk per sample")
        if observation.shape != (batch, self.obs_dim) or step.numel() != batch:
            raise ValueError("Expected one observation vector and diffusion step per sample")
        phase = step.reshape(batch, 1) * self.frequency
        time = torch.cat((phase.sin(), phase.cos()), dim=-1).unsqueeze(1)
        obs = self.obs_proj(observation.reshape(batch, self.obs_steps, -1))
        memory = self.cond_mlp(self.dropout(torch.cat((time, obs), dim=1) + self.cond_pos_emb))
        actions = self.dropout(self.action_proj(noisy_actions) + self.pos_emb)
        output = self.decoder(actions, memory, tgt_mask=self.tgt_mask, memory_mask=self.memory_mask)
        return self.head(self.norm(output))
