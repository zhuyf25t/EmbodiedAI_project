"""Shared training and deployment contract for an imitation policy."""
from abc import ABC, abstractmethod

import torch
from torch import nn


class Policy(nn.Module, ABC):
    def set_normalization(self, stats):
        # Nonpersistent buffers follow the device without changing old state_dict keys.
        device = next(self.parameters()).device
        if getattr(self.cfg, "normalization", "zscore") == "minmax":
            for name in ("action", "state"):
                low, high = (torch.as_tensor(stats[name+k], dtype=torch.float32, device=device)
                             for k in ("_min","_max"))
                if (low.shape != (self.cfg.state_dim,) or low.shape != high.shape
                        or not (torch.isfinite(low) & torch.isfinite(high) & (high >= low)).all()):
                    raise ValueError(f"Invalid minmax statistics for {name}")
                span = high - low
                self.register_buffer(name+"_center", low+span/2, persistent=False)
                self.register_buffer(name+"_scale", torch.where(span < 1e-4, 1., span/2), persistent=False)
            return
        for key in ("state_mean", "state_std", "action_mean", "action_std"):
            value = torch.as_tensor(stats[key], dtype=torch.float32, device=device)
            if (value.shape != (self.cfg.state_dim,) or not torch.isfinite(value).all()
                    or (key.endswith("_std") and (value <= 0).any())):
                raise ValueError(f"Invalid normalization for {key}")
            self.register_buffer(key, value, persistent=False)

    @abstractmethod
    def compute_loss(self, batch, *, generator=None):
        """Use normalized demo states and actions; return loss and component metrics."""

    @abstractmethod
    def predict_chunk(self, obs):
        """Use measured states in physical units; return physical absolute joint targets."""

    @abstractmethod
    def optimizer_groups(self, schedule):
        """Parameter groups for AdamW, including policy-specific learning rates."""

    @abstractmethod
    def protocol(self):
        """Return policy-specific deployment metadata."""

    @abstractmethod
    def metric_weights(self, batch):
        """Denominators for aggregating this policy's component metrics across batches."""

    @abstractmethod
    def validation_loss(self, components):
        """Reconstruct the offline validation loss from epoch-wide component means."""
