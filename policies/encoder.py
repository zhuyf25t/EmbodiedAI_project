"""Shared ImageNet backbone and full-frame camera feature extraction."""
import math

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops.misc import FrozenBatchNorm2d


def sine_1d(position, dim):
    if dim % 2:
        raise ValueError("Sine embedding dimension must be even")
    frequency = torch.exp(
        -math.log(10000.0) * torch.arange(0, dim, 2, device=position.device) / dim
    )
    angle = position.float().unsqueeze(-1) * frequency
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)


def sine_2d(height, width, dim, device):
    # 与特征 flatten(2) 一致：行优先；两个坐标各占一半通道。
    if dim % 4:
        raise ValueError("2D sine embedding dimension must be divisible by 4")
    y = (torch.arange(height, device=device) + 0.5) / height * 2 * math.pi
    x = (torch.arange(width, device=device) + 0.5) / width * 2 * math.pi
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.cat((sine_1d(yy, dim // 2), sine_1d(xx, dim // 2)), -1).reshape(-1, dim)


def camera_backbone(pretrained):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
    return nn.Sequential(*list(model.children())[:-2])


def camera_tokens(images, mean, std, backbone, projection, camera_pos, visual_type=None):
    pixels = (images.float() / 255.0 - mean) / std
    features = projection(backbone(pixels.flatten(0, 2)))
    _, d, h, w = features.shape
    b, n = images.shape[:2]
    visual = features.flatten(2).transpose(1, 2).reshape(b, n, -1, d)
    positions = sine_2d(h, w, d, images.device)[None] + camera_pos[:, None]
    if visual_type is not None:
        positions = positions + visual_type
    return visual, positions.reshape(-1, d)


def history_tokens(state, visual, image_pos, obs_pad, state_pos):
    """One proprioceptive token and all spatial camera tokens per observed tick."""
    b, n, d = state.shape
    observed = torch.cat((state[:, :, None], visual), dim=2)
    positions = torch.cat((state_pos, image_pos))[None].expand(n, -1, -1)
    positions = positions + sine_1d(torch.arange(n, device=state.device), d)[:, None]
    mask = obs_pad.repeat_interleave(observed.size(2), dim=1) if obs_pad is not None else None
    return observed.flatten(1, 2), positions.flatten(0, 1), mask
