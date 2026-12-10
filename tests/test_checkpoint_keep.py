from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from contracts import SCENE_VERSION
from tests.test_act_training import add_episode
from training.files import atomic_json
from training.train import parse_args
from training.trainer import train


class CheckpointKeepTest(unittest.TestCase):
    def test_candidates_and_last_only(self):
        for keep in (["last", "best_loss", "every"], ["last"]):
            with self.subTest(keep=keep), tempfile.TemporaryDirectory() as temp, chdir(temp):
                batch = Path("data/trial")
                manifest = dict(format="vista-batch-v1", name="trial", scene_version=SCENE_VERSION, tasks={})
                for seed in range(2):
                    add_episode(batch, "lift", seed, manifest)
                cmd = ["--out","trial","--task","lift","--device","cpu","--no-pretrained"]
                recipe = parse_args(cmd).recipe
                recipe["model"].update(image_hw=[32,32], hidden_dim=16, dim_feedforward=32, nheads=4,
                                       encoder_layers=1, decoder_layers=1, posterior_layers=1, chunk_size=8)
                recipe["training"].update(workers=0, epochs=10, batch_size=2)
                recipe["checkpoints"] = dict(keep=keep, every=5)
                atomic_json("config.json", recipe)
                calls = []
                def observe(path, epoch, info):
                    self.assertTrue(path.exists())
                    calls.append(epoch)
                with patch("policies.act.policy.camera_backbone",
                           return_value=nn.Sequential(nn.Conv2d(3,512,1), nn.AdaptiveAvgPool2d(1))):
                    train(parse_args(cmd + ["--config","config.json"]), torch.device("cpu"), observe)
                run = Path("output/act/trial/lift")
                last = torch.load(run / "last.pt", weights_only=True)
                self.assertNotIn("ema_decay", recipe["training"])
                self.assertNotIn("ema_model", last)
                self.assertNotIn("ema_updates", last)
                names = {p.name for p in run.glob("*.pt")}
                if "every" in keep:
                    exported = torch.load(run / "ckpt_epoch_010.pt", weights_only=True)
                    for key, value in last["model"].items():
                        torch.testing.assert_close(value, exported["model"][key])
                    self.assertEqual(calls, [5,10])
                    self.assertEqual(names, {"last.pt","best_loss.pt","ckpt_epoch_005.pt","ckpt_epoch_010.pt"})
                else:
                    self.assertEqual(names, {"last.pt"})
                    self.assertEqual(calls, [])
