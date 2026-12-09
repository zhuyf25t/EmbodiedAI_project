"""Conditional flow matching on the straight path from Gaussian noise to actions."""
import torch

from policies.generative import ChunkPolicy


class FlowMatchingPolicy(ChunkPolicy):
    policy_type = "flow_matching"
    sampler = "euler"

    def training_path(self, labels, noise, generator):
        t = torch.rand(len(labels), device=labels.device, generator=generator)
        return torch.lerp(noise, labels, t[:, None, None]), t, labels - noise

    def sample(self, chunk, context):
        steps = self.cfg.inference_steps
        for i in range(steps):
            time = chunk.new_full((len(chunk),), i / steps)
            chunk = chunk + self.field(chunk, time, context) / steps
        return chunk
