"""Check the DP/FM training paths, samplers and padded action/observation contracts."""
from dataclasses import asdict
import unittest
from unittest.mock import patch

import torch

from policies.registry import policy_classes
from tests.test_act_rollout import fixture
from training.checkpoint import inference_checkpoint, load_policy
from training.selection import selection_seeds
from training.train import parse_args


class GenerativePolicyTest(unittest.TestCase):
    def make_policy(self, name, task="lift"):
        saved = fixture(task)
        config_type, policy_type = policy_classes(name)
        cfg = config_type(cameras=tuple(saved["protocol"]["cameras"]), state_dim=len(saved["stats"]["state_std"]),
                          image_hw=(32, 32), chunk_size=8, n_obs_steps=2, hidden_dim=32, nheads=4,
                          dim_feedforward=64, decoder_layers=1, dropout=0, inference_steps=4)
        model = policy_type(cfg, pretrained=False).eval()
        model.set_normalization(saved["stats"])
        return model, saved

    def test_recipes_and_exact_targets(self):
        for name in ("diffusion", "flow_matching"):
            with self.subTest(policy=name):
                args = parse_args(["--task", "lift", "--out", "check", "--policy", name])
                self.assertEqual(args.config.name, f"{name}.yaml")
                self.assertEqual(policy_classes(name)[1].__module__, f"policies.{name}.policy")
                self.assertEqual(args.recipe["model"]["n_obs_steps"], 2)
                model, _ = self.make_policy(name)
                labels, noise = torch.randn(3, 8, 6), torch.randn(3, 8, 6)
                noisy, time, target = model.training_path(labels, noise, torch.Generator().manual_seed(7))
                if name == "diffusion":
                    alpha = model.alpha_bar[(time * (model.cfg.diffusion_steps-1)).round().long(), None, None]
                    torch.testing.assert_close(target, noise)
                    torch.testing.assert_close(noisy, alpha.sqrt()*labels + (1-alpha).sqrt()*noise)
                    def oracle(chunk, time, context):
                        a = model.alpha_bar[(time * (model.cfg.diffusion_steps-1)).round().long(), None, None]
                        return (chunk - a.sqrt()*labels) / (1-a).sqrt()
                else:
                    torch.testing.assert_close(target, labels-noise)
                    torch.testing.assert_close(noisy, torch.lerp(noise, labels, time[:, None, None]))
                    def oracle(chunk, time, context):
                        return labels-noise
                with patch.object(model, "field", side_effect=oracle) as field:
                    torch.testing.assert_close(model.sample(noise, None), labels)
                    self.assertEqual(field.call_count, 4)

    def test_selection_seeds_remain_outside_demos_and_final_test(self):
        args = parse_args(["--out", "check", "--task", "lift", "--policy", "diffusion"])
        self.assertNotIn("selection", args.recipe)
        self.assertEqual(args.epochs, 50)
        options = dict(interval=10, episodes=30, seed_start=10000, workers=4, max_ticks=1000)
        demos = {"train": [{"seed": 42}], "validation": [{"seed": 43}]}
        self.assertEqual(selection_seeds(options, demos), list(range(10000, 10030)))
        for start in (42, 43, 1000):
            with self.assertRaisesRegex(ValueError, "overlap"):
                selection_seeds({**options, "seed_start": start}, demos)
        model, saved = self.make_policy("diffusion")
        saved.update(config=asdict(model.cfg), model=model.state_dict())
        saved["protocol"].update(model.protocol(), selection_seeds=[10000])
        with self.assertRaisesRegex(ValueError, "overlap"):
            load_policy(saved, "lift", [10000], torch.device("cpu"))

    def test_dual_arm_masks_physical_units_and_ema_reload(self):
        for name in ("diffusion", "flow_matching"):
            with self.subTest(policy=name):
                model, saved = self.make_policy(name, "sort")
                cfg = model.cfg
                batch = dict(images=torch.randint(256, (1, 2, 3, 3, 32, 32), dtype=torch.uint8),
                             state=torch.randn(1, 2, 12), obs_pad=torch.tensor([[True, False]]),
                             action=torch.randn(1, 8, 12), pad=torch.tensor([[False]*3 + [True]*5]))
                changed = {key: value.clone() for key, value in batch.items()}
                changed["images"][:, 0] = 255
                changed["state"][:, 0] = 42
                changed["action"][:, 3:] = 1e6
                for sample in (batch, changed):
                    sample["action_noise"] = torch.zeros_like(batch["action"])
                def loss(sample):
                    return model.compute_loss(sample, generator=torch.Generator().manual_seed(9))["loss"]
                torch.testing.assert_close(loss(batch), loss(changed))
                loss(batch).backward()
                self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())
                with torch.no_grad():
                    predicted = model.predict_chunk(batch)
                    self.assertEqual(predicted.shape, (1, 8, 12))
                    torch.testing.assert_close(predicted, model.predict_chunk(changed))
                    saved["stats"]["action_std"] = [2.] * 12
                    saved["stats"]["action_mean"] = [3.] * 12
                    saved["protocol"].update(model.protocol())
                    saved.update(config=asdict(cfg), model={}, ema_model=model.state_dict())
                    best = inference_checkpoint(saved)
                    self.assertNotIn("ema_model", best)
                    for weights in (saved, best):
                        restored = load_policy(weights, "sort", [1000], torch.device("cpu"))
                        torch.testing.assert_close(restored.predict_chunk(batch), predicted*2 + 3)
