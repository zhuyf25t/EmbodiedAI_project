"""Resume with EMA intact after an interrupted checkpoint callback."""
from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from contracts import SCENE_VERSION
from tests.test_act_training import add_episode
from training.files import atomic_json, read_json
from training.train import parse_args
from training.trainer import train


class TrainingResumeTest(unittest.TestCase):
    def test_resume_recovers_ema_timing_and_pending_callback(self):
        for policy in ("diffusion_cnn", "diffusion_transformer"):
            with self.subTest(policy=policy):
                self.check_resume(policy)

    def check_resume(self, policy):
        with tempfile.TemporaryDirectory() as scratch, chdir(scratch):
            batch = Path("data/example")
            manifest = dict(format="vista-batch-v1", name="example", scene_version=SCENE_VERSION, tasks={})
            for seed in range(2):
                add_episode(batch, "lift", seed, manifest)
            cmd = ["--out", "example", "--task", "lift", "--policy", policy, "--device", "cpu"]
            recipe = parse_args(cmd).recipe
            recipe["model"].update(image_hw=[32,32], crop_hw=[28,28], chunk_size=8,
                                   time_embed_dim=16, keypoints=4)
            if policy == "diffusion_transformer":
                recipe["model"].update(n_layer=2, n_emb=16, n_head=4)
            else:
                recipe["model"].update(down_dims=[8,16,32], n_groups=4)
            recipe["checkpoints"] = dict(keep=["last", "best_loss", "every"], every=2)
            recipe["training"].update(workers=0, epochs=3, batch_size=2)
            atomic_json("small.json", recipe)
            path = Path("output") / policy / "example/lift"
            calls = []
            def callback(path, epoch, info):
                calls.append(epoch)
                self.assertTrue(path.exists())
                if len(calls) == 1:
                    raise RuntimeError("interrupted validation")
            def backbone(pretrained):
                return nn.Sequential(nn.Conv2d(3, 512, 1), nn.AdaptiveAvgPool2d(1))
            module = "policies.backbones.obs_encoder"
            with patch(module + ".camera_backbone", side_effect=backbone):
                with self.assertRaisesRegex(RuntimeError, "interrupted validation"):
                    train(parse_args(cmd + ["--config", "small.json", "--no-pretrained"]), torch.device("cpu"), callback)
                self.assertTrue((path / "best_loss.pt").exists())
                first = read_json(path / "runtime.json")
                self.assertEqual(first["epoch"], 1)
                if policy == "diffusion_transformer":
                    changed = read_json("small.json")
                    changed["training"]["encoder_weight_decay"] *= 10
                    atomic_json("changed.json", changed)
                    with self.assertRaisesRegex(ValueError, "encoder_weight_decay"):
                        train(parse_args(cmd + ["--resume", "--config", "changed.json"]), torch.device("cpu"))
                train(parse_args(cmd + ["--resume"]), torch.device("cpu"), callback)
            runtime = read_json(path / "runtime.json")
            self.assertEqual(runtime["epoch"], 3)
            self.assertEqual(calls, [2, 2, 3])
            self.assertGreater(runtime["timing"]["wall_seconds"], first["timing"]["wall_seconds"])
            last = torch.load(path / "last.pt", weights_only=True)
            best = torch.load(path / "best_loss.pt", weights_only=True)
            self.assertEqual(last["epoch"], 3)
            self.assertGreater(last["ema_updates"], 3)
            self.assertIn("ema_model", last)
            self.assertEqual(best["epoch"], runtime["best_epoch"])
            candidate = torch.load(path / "ckpt_epoch_003.pt", weights_only=True)
            for key in last["ema_model"]:
                torch.testing.assert_close(candidate["model"][key], last["ema_model"][key])
            self.assertNotIn("optimizer", best)
