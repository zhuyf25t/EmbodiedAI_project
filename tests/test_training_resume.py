"""Recover before the first scored checkpoint and keep the best validation rollout."""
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
    def test_resume_recovers_ema_timing_and_rollout_selection(self):
        for policy in ("diffusion", "flow_matching"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as scratch, chdir(scratch):
                batch = Path("data/example")
                manifest = dict(format="vista-batch-v1", name="example", scene_version=SCENE_VERSION, tasks={})
                for seed in range(2):
                    add_episode(batch, "lift", seed, manifest)
                cmd = ["--out", "example", "--task", "lift", "--policy", policy, "--device", "cpu"]
                recipe = parse_args(cmd).recipe
                recipe["model"].update(image_hw=[32, 32], hidden_dim=16, dim_feedforward=32, nheads=4,
                                       decoder_layers=1, chunk_size=8)
                recipe["selection"] = dict(interval=2, episodes=2, seed_start=10000, workers=1, max_ticks=10)
                recipe["training"].update(workers=0, epochs=3, batch_size=2)
                atomic_json("small.json", recipe)
                path = Path("output") / policy / "example/lift"
                scores = [RuntimeError("interrupted validation"),
                          dict(success_rate=1., successes=2, total=2),
                          dict(success_rate=.5, successes=1, total=2)]
                def backbone(pretrained):
                    return nn.Sequential(nn.Conv2d(3, 512, 1), nn.AdaptiveAvgPool2d(1))
                with patch("policies.generative.camera_backbone", side_effect=backbone), \
                     patch("training.selection.closed_loop_validation", side_effect=scores):
                    with self.assertRaisesRegex(RuntimeError, "interrupted validation"):
                        train(parse_args(cmd + ["--config", "small.json", "--no-pretrained"]), torch.device("cpu"))
                    self.assertFalse((path / "best.pt").exists())
                    first = read_json(path / "runtime.json")
                    self.assertEqual((first["epoch"], first["best_epoch"]), (1, 0))
                    train(parse_args(cmd + ["--resume"]), torch.device("cpu"))
                runtime = read_json(path / "runtime.json")
                self.assertEqual((runtime["epoch"], runtime["best_epoch"], runtime["best_score"]), (3, 2, 1.))
                self.assertGreater(runtime["timing"]["wall_seconds"], first["timing"]["wall_seconds"])
                last = torch.load(path / "last.pt", weights_only=True)
                best = torch.load(path / "best.pt", weights_only=True)
                self.assertEqual(last["epoch"], 3)
                self.assertGreater(last["ema_updates"], 3)
                self.assertIn("ema_model", last)
                self.assertEqual(best["epoch"], 2)
                self.assertEqual(best["closed_loop_validation"]["success_rate"], 1.)
                self.assertNotIn("optimizer", best)
