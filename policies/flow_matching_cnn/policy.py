from dataclasses import dataclass
import torch
from policies.cnn_policy import CNNChunkPolicy, ChunkConfig


@dataclass(frozen=True)
class FlowConfig(ChunkConfig):
    pass


class FlowMatchingPolicy(CNNChunkPolicy):
    policy_type = "flow_matching_cnn"
    sampler = "euler"

    def training_path(self, actions, noise, generator):
        # Inverse CDF of Beta(1.5, 1); explicit generator keeps offline validation repeatable.
        u = torch.rand((len(actions),),device=actions.device,generator=generator).pow(1/1.5)
        t = .999 * (1-u)
        return torch.lerp(noise, actions, t[:,None,None]), t*1000, actions-noise

    def sample(self, x, condition):
        steps = self.cfg.inference_steps
        for i in range(steps):
            x = x + self.unet(x, x.new_full((len(x),),1000*i/steps), condition) / steps
        return x.clamp(-1,1)
