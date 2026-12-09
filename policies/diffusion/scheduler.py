"""Cosine DDPM forward noise schedule and zero-eta DDIM reverse updates."""
import math

import torch


def cosine_alpha_bar(steps):
    t = torch.arange(steps + 1, dtype=torch.float64) / steps
    curve = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
    betas = (1 - curve[1:] / curve[:-1]).clamp(max=.999)
    return (1 - betas).cumprod(0).float()


def inference_timesteps(training_steps, sampling_steps):
    if sampling_steps == 1:
        return (training_steps - 1,)
    # Leading DDIM spacing, e.g. 90, 80, ..., 0 for 100/10.
    return tuple(i * training_steps // sampling_steps for i in reversed(range(sampling_steps)))


def add_noise(actions, noise, alpha):
    return alpha.sqrt() * actions + (1 - alpha).sqrt() * noise


def ddim_step(chunk, predicted_noise, alpha, previous_alpha):
    clean = (chunk - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()
    if previous_alpha is None:
        return clean
    return previous_alpha.sqrt() * clean + (1 - previous_alpha).sqrt() * predicted_noise
