from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
from dataclasses import asdict
from tests.test_act_rollout import fixture
from policies.act.policy import ACT, ModelConfig
from evaluation.sweep import evaluate_checkpoint


class VideoSeedsTest(unittest.TestCase):
    def test_first_two_filmed_and_all_episodes_recorded(self):
        with TemporaryDirectory() as temp:
            run=Path(temp)
            saved=fixture("lift")
            saved["model"]=ACT(ModelConfig(**saved["config"]),pretrained=False).state_dict()
            path=run/"weights.pt"
            torch.save(saved,path)
            protocol=dict(seed_start=500, episodes=3, workers=1, policy_seed=42, video_seeds=2, max_ticks=2)
            report=evaluate_checkpoint(path, "lift", protocol, run, torch.device("cpu"))
            self.assertEqual(len(report["episodes"]),3)
            self.assertEqual(len(list(run.glob("seed-*.json"))),3)
            self.assertEqual({p.name.split("-")[1] for p in run.glob("*.mp4")},{"500","501"})
