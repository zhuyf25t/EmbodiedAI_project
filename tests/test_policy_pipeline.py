"""Standard preprocessing, cross-episode boundaries, policy units and history cadence."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from demos.vista_hdf5 import Demonstrations
from demos.split import snapshot
from demos.windows import collate_windows
from evaluation.metrics import paired, summary
from evaluation.sim_worker import ObservationHistory
from policies.act.policy import ACT, ModelConfig
from training.checkpoint import validate_checkpoint
from training.trainer import run_epoch
from tests.test_act_training import add_episode
from tests.test_act_rollout import fixture
from contracts import SCENE_VERSION


class PipelineTest(unittest.TestCase):
    def test_windows_and_new_training_api(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            manifest = dict(format="vista-batch-v1", name=batch.name, scene_version=SCENE_VERSION, tasks={})
            for seed in range(3):
                add_episode(batch, "lift", seed, manifest)
            split = snapshot(batch, "lift")
            cfg = ModelConfig(n_obs_steps=2, chunk_size=4, image_hw=(32, 32), hidden_dim=32,
                              nheads=4, dim_feedforward=64, encoder_layers=1, decoder_layers=1,
                              posterior_layers=1)
            ds = Demonstrations(batch, "lift", split["train"], cfg)
            start = ds.ends[0]
            self.assertTrue(ds[start - 1]["pad"][1:].all())
            row = ds[start]
            self.assertEqual(row["obs_pad"].tolist(), [True, False])
            np.testing.assert_array_equal(row["state"][0], row["state"][1])
            self.assertFalse(np.array_equal(ds[start - 1]["state"][1], row["state"][0]))
            self.assertEqual(ds[start + 1]["obs_pad"].tolist(), [False, False])
            self.assertEqual(row["task"], "lift")
            self.assertIn("prompt", row)
            model = ACT(cfg, pretrained=False)
            model.set_normalization(ds.stats)
            loader = DataLoader(ds, batch_size=2, collate_fn=collate_windows)
            model.eval()
            sample = next(iter(loader))
            obs = {**sample, "state": sample["state"] * model.state_std + model.state_mean}
            with torch.no_grad():
                prediction = model.predict_chunk(obs)
                changed = {**obs, "images": obs["images"].clone(), "state": obs["state"].clone()}
                changed["images"][0, 0] = 255
                changed["state"][0, 0] = 900
                torch.testing.assert_close(prediction[0], model.predict_chunk(changed)[0])
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            self.assertTrue(np.isfinite(run_epoch(model, loader, torch.device("cpu"), optimizer)["loss"]))

    def test_single_frame_batch_keeps_legacy_convolution_layout(self):
        # The default collator treats four- and five-dimensional samples differently.
        hwc = np.arange(2 * 32 * 32 * 3, dtype=np.uint8).reshape(2, 32, 32, 3)
        rgb = hwc.transpose(0, 3, 1, 2)
        legacy = default_collate([rgb, rgb])
        batch = collate_windows([{"images": rgb[None]}, {"images": rgb[None]}])
        torch.testing.assert_close(batch["images"][:, 0], legacy, check_stride=True)

    def test_rolling_history_uses_adjacent_ticks(self):
        history = ObservationHistory(2)
        for tick in range(9):
            history.append(np.uint8([tick]), np.float32([tick]))
            if tick in (0, 8):
                obs = history.observation("sort", "instruction")
                self.assertEqual(obs["images"][:, 0].tolist(), [max(0, tick - 1), tick])
                self.assertEqual(obs["state"][:, 0].tolist(), [max(0, tick - 1), tick])
                self.assertEqual(obs["obs_pad"].tolist(), [tick == 0, False])
                self.assertEqual(obs["prompt"], "instruction")

    def test_checkpoint_preprocessing_and_history(self):
        saved = fixture("stack")
        saved["preprocessing"] = "crop-front"
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            validate_checkpoint(saved, "stack", [1000])
        saved["preprocessing"] = "standard"
        validate_checkpoint(saved, "stack", [1000])
        saved["protocol"]["n_obs_steps"] = 2
        with self.assertRaisesRegex(ValueError, "protocol"):
            validate_checkpoint(saved, "stack", [1000])

    def test_two_frame_cli_stops_inside_second_chunk(self):
        saved = fixture("stack")
        saved["config"]["n_obs_steps"] = saved["protocol"]["n_obs_steps"] = 2
        saved["model"] = ACT(ModelConfig(**saved["config"]), pretrained=False).state_dict()
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weight = root / "two-frames.pt"
            torch.save(saved, weight)
            command = [sys.executable, "-B", "-m", "evaluation.rollout", "--checkpoint", str(weight),
                       "--out", str(root / "eval"), "--episodes", "1", "--threads", "1", "--max-ticks", "10"]
            env = {**os.environ, "PYTHONPATH": str(project), "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
            run = subprocess.run(command, env=env, cwd=root, capture_output=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr.decode(errors="replace"))
            report_path, = (root / "eval").glob("*/summary.json")
            report = json.loads(report_path.read_text("utf8"))
            self.assertEqual(report["max_ticks"], 10)
            self.assertEqual(report["episodes"][0]["ticks"], 10)
            self.assertEqual(report["episodes"][0]["video_frames"], 11)

    def test_curve_and_paired_seed_alignment(self):
        rows = [dict(seed=9, ticks=5, success=True), dict(seed=8, ticks=10, success=False)]
        a = dict(task="stack", max_ticks=10, **summary(rows, max_ticks=10))
        self.assertEqual([r["rate"] for r in a["success_by_tick"]], [0, .5, .5])
        self.assertEqual([r["seed"] for r in paired(a, dict(a, episodes=rows[::-1]))], [8, 9])
        with self.assertRaises(ValueError):
            paired(a, dict(a, max_ticks=20))
