import unittest

import torch

from policies.backbones.transformer1d import TransformerDenoiser
from policies.diffusion_transformer import DiffusionTransformerConfig


def denoiser(**changes):
    fields = dict(n_layer=2, n_head=4, n_emb=32, time_embed_dim=32, chunk_size=8)
    cfg = DiffusionTransformerConfig(**{**fields, **changes})
    return TransformerDenoiser(cfg, 24 * cfg.n_obs_steps).eval()


class TransformerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.actions = torch.randn(2, 8, 6)
        self.steps = torch.tensor([4, 81])
        self.obs = torch.randn(2, 24)

    @torch.no_grad()
    def test_shape_causality_and_conditioning(self):
        model = denoiser()
        reference = model(self.actions, self.steps, self.obs)
        self.assertEqual(reference.shape, self.actions.shape)
        self.assertEqual(tuple(model.memory_mask.shape), (8, 2))
        self.assertFalse(model.memory_mask.any())
        for t in (0, 3, 6):
            changed = self.actions.clone()
            changed[:, t + 1:] += 10.
            result = model(changed, self.steps, self.obs)
            self.assertTrue(torch.equal(reference[:, :t + 1], result[:, :t + 1]))
            self.assertFalse(torch.equal(reference[:, t + 1:], result[:, t + 1:]))
        self.assertFalse(torch.equal(reference, model(self.actions, self.steps + 1, self.obs)))
        self.assertFalse(torch.equal(reference, model(self.actions, self.steps, self.obs + 1)))

    @torch.no_grad()
    def test_each_observation_is_a_separate_causal_memory_token(self):
        model = denoiser(n_obs_steps=3)
        obs = self.obs.repeat(1, 3)
        self.assertEqual(model.memory_mask[:3].tolist(), [
            [False, False, True, True], [False, False, False, True], [False] * 4])
        ref = model(self.actions, self.steps, obs)
        obs[:, -24:] += 1
        changed = model(self.actions, self.steps, obs)
        self.assertTrue(torch.equal(ref[:, :2], changed[:, :2]))
        self.assertFalse(torch.equal(ref[:, 2:], changed[:, 2:]))
        bidirectional = denoiser(causal_attn=False)
        self.assertIsNone(bidirectional.tgt_mask)
        self.assertIsNone(bidirectional.memory_mask)

    def test_config_and_initialization(self):
        for fields in (dict(n_head=3), dict(n_head=0), dict(time_embed_dim=16), dict(n_layer=0),
                       dict(obs_tokens="pixel"), dict(diffusion_steps=5)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                denoiser(**fields)
        with self.assertRaisesRegex(NotImplementedError, "camera"):
            denoiser(obs_tokens="camera")
        model = denoiser()
        self.assertTrue(model.pos_emb.any() and model.cond_pos_emb.any())
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                self.assertTrue(torch.equal(param, torch.zeros_like(param)), name)
            if "norm" in name and name.endswith("weight"):
                self.assertTrue(torch.equal(param, torch.ones_like(param)), name)
        self.assertFalse(torch.equal(model.decoder.layers[0].self_attn.in_proj_weight,
                                     model.decoder.layers[1].self_attn.in_proj_weight))
