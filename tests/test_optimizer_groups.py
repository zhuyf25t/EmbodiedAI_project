import unittest

import torch

from policies.diffusion_transformer import DiffusionTransformerConfig
from tests.cnn_fixtures import model_for
from training.train import parse_args


class OptimizerGroupsTest(unittest.TestCase):
    def test_defaults_and_group_ownership(self):
        args = parse_args(["--policy", "diffusion_transformer", "--out", "test", "--task", "sort"])
        cfg = DiffusionTransformerConfig(**args.recipe["model"])
        self.assertEqual((cfg.n_emb, cfg.n_head, cfg.n_layer, cfg.obs_tokens), (256, 4, 8, "step"))
        self.assertEqual((args.epochs, args.batch_size, args.workers, args.recipe["checkpoints"]["every"]),
                         (100, 64, 8, 5))
        schedule = args.recipe["training"]
        self.assertEqual((schedule["betas"], schedule["warmup_steps"], schedule["ema_decay"]),
                         ([.9, .95], 1000, .995))
        model = model_for("diffusion_transformer", "sort")
        groups = model.optimizer_groups(schedule)
        optimizer = torch.optim.AdamW(groups, weight_decay=schedule["weight_decay"])
        self.assertEqual([(g["lr"], g["weight_decay"]) for g in optimizer.param_groups],
                         [(1e-5, 1e-6), (1e-4, 1e-6), (1e-4, 1e-3), (1e-4, 0.)])
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        self.assertTrue(all(g["params"] for g in groups))
        owner = {id(p): i for i, g in enumerate(groups) for p in g["params"]}
        for name, p in model.named_parameters():
            if name.startswith("encoder."):
                expected = 0 if ".backbone." in name else 1
            elif name.endswith(("bias", "pos_emb")) or "norm" in name:
                expected = 3
            else:
                expected = 2
            self.assertEqual(owner[id(p)], expected, name)
        self.assertFalse(any(k.startswith(("unet.", "denoiser.")) for k in model.state_dict()))
        self.assertIs(model.denoiser, model.transformer)
