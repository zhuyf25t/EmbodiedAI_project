"""Temporal U-Net with the global conditioning path from Diffusion Policy."""
import math

import torch
from torch import nn


def conv_block(cin, cout, kernel, groups):
    return nn.Sequential(nn.Conv1d(cin, cout, kernel, padding=kernel // 2),
                         nn.GroupNorm(groups, cout), nn.Mish())


class FiLMResidualBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, kernel, groups):
        super().__init__()
        self.first = conv_block(cin, cout, kernel, groups)
        self.second = conv_block(cout, cout, kernel, groups)
        self.affine = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.shortcut = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)

    def forward(self, x, condition):
        scale, shift = self.affine(condition).unsqueeze(-1).chunk(2, dim=1)
        return self.shortcut(x) + self.second(scale * self.first(x) + shift)


class ConditionalUnet1D(nn.Module):
    def __init__(self, cfg, obs_dim):
        super().__init__()
        if cfg.chunk_size % 4 or len(cfg.down_dims) != 3:
            raise ValueError("Three U-Net scales require a horizon divisible by 4")
        widths = cfg.down_dims
        dim = cfg.time_embed_dim
        half = dim // 2
        frequency = torch.exp(torch.arange(half) * (-math.log(10000.0) / max(half - 1, 1)))
        self.register_buffer("frequency", frequency, persistent=False)
        self.embed = nn.Sequential(nn.Linear(dim, 4 * dim), nn.Mish(), nn.Linear(4 * dim, dim))

        def block(cin, cout):
            return FiLMResidualBlock(cin, cout, dim + obs_dim, cfg.kernel_size, cfg.n_groups)

        self.encoders = nn.ModuleList()
        self.down = nn.ModuleList()
        for i, width in enumerate(widths):
            cin = cfg.state_dim if i == 0 else widths[i-1]
            self.encoders.append(nn.ModuleList([block(cin, width), block(width, width)]))
            self.down.append(nn.Conv1d(width, width, 3, stride=2, padding=1)
                             if i < len(widths)-1 else nn.Identity())
        self.middle = nn.ModuleList([block(widths[-1], widths[-1]) for _ in range(2)])
        self.up = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(len(widths)-1)):
            width = widths[i]
            self.decoders.append(nn.ModuleList([block(2 * widths[i+1], width), block(width, width)]))
            self.up.append(nn.ConvTranspose1d(width, width, 4, stride=2, padding=1))
        self.head = nn.Sequential(conv_block(widths[0], widths[0], cfg.kernel_size, cfg.n_groups),
                                  nn.Conv1d(widths[0], cfg.state_dim, 1))

    def forward(self, noisy_actions, step, observation):
        phase = step.reshape(-1, 1) * self.frequency
        time = self.embed(torch.cat((phase.sin(), phase.cos()), dim=-1))
        condition = torch.cat((time, observation), dim=-1)
        x = noisy_actions.transpose(1, 2)  # [batch, joint, control tick]
        skips = []
        for blocks, down in zip(self.encoders, self.down):
            for layer in blocks:
                x = layer(x, condition)
            skips.append(x)
            x = down(x)
        for layer in self.middle:
            x = layer(x, condition)
        # The original global-condition decoder merges the two deepest skips
        # before upsampling. The first full-resolution stage feeds the encoder.
        for blocks, up, skip in zip(self.decoders, self.up, reversed(skips)):
            x = torch.cat((x, skip), dim=1)
            for layer in blocks:
                x = layer(x, condition)
            x = up(x)
        return self.head(x).transpose(1, 2)
