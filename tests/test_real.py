"""CPU regression fixtures, no hardware, downloaded weights or course data required."""
from contextlib import chdir
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from contracts import CONTROL_HZ
from demos.dataset import datasets, reuse_split
from demos.import_lerobot import convert, unpack as unpack_zip
from demos.quality import inspect_episode, RELEASE
from demos.real_protocol import PROMPTS, TASKS, real_sensors
from demos.split import snapshot
from deployment.checks import check_real
from deployment.dummy_eval import DummyPolicy, DummyPolicyConfig
from deployment.export import export
from deployment.observation import task_for, unpack
from deployment.runtime import load_task
from evaluation.checks import validate_checkpoint
from evaluation.console_log import summarize_run
from evaluation.real_metrics import grip_events, measure
from evaluation.real_offline import evaluate
from policies.act import ModelConfig
from training.files import atomic_json, read_json
from training.train import parse_args
from training.trainer import train


def parquet(rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    stream = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), stream)
    return stream.getvalue()


def fake_video(n):
    import av
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as video:
        stream = video.add_stream("mpeg4", rate=30)
        stream.width, stream.height = 640, 480
        stream.pix_fmt = "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((480, 640, 3), 10*i, "u1"), format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    return buf.getvalue()


def fixture(path):
    n = 5
    video = fake_video(n*2)
    with ZipFile(path, "w") as z:
        for task in TASKS:
            root = f"eai/{task}/"
            cams, joints = real_sensors(task)
            features = {k: dict(names=[j+".pos" for j in joints]) for k in ("observation.state", "action")}
            rows, data = [], []
            for i in range(2):
                meta = dict(episode_index=i, length=n, dataset_from_index=i*n, dataset_to_index=(i+1)*n,
                            tasks=[PROMPTS[task][-1]])
                meta.update({"data/chunk_index": 0, "data/file_index": 0})
                for cam in cams:
                    name = "observation.images." + cam
                    features[name] = dict(shape=[480, 640, 3], info={"video.fps": 30})
                    prefix = "videos/" + name + "/"
                    meta.update({prefix+"chunk_index": 0, prefix+"file_index": 0,
                                 prefix+"from_timestamp": i*n/30, prefix+"to_timestamp": (i+1)*n/30})
                    if not i:
                        z.writestr(root+prefix+"chunk-000/file-000.mp4", video)
                rows.append(meta)
                for t in range(n):
                    x = i*20 + t
                    data.append({"observation.state": [x]*len(joints), "action": [x+1]*len(joints),
                                 "frame_index": t, "episode_index": i, "index": i*n+t, "timestamp": t/30})
            z.writestr(root+"meta/info.json", json.dumps(dict(codebase_version="v3.0", fps=30,
                       total_episodes=2, total_frames=2*n, features=features)))
            z.writestr(root+"meta/episodes/chunk-000/file-000.parquet", parquet(rows))
            z.writestr(root+"data/chunk-000/file-000.parquet", parquet(data))


def fit_small(task, policy):
    args = parse_args(["--policy", policy, "--out", "test", "--task", task, "--data", "run02",
                       "--device", "cpu", "--epochs", "1", "--batch-size", "5", "--workers", "0",
                       "--no-pretrained"])
    assert args.recipe["domain"] == "real" and args.recipe["training"]["epochs"] == 100
    model = args.recipe["model"]
    model.update(image_hw=[64, 64], chunk_size=8)
    if policy == "act":
        model.update(hidden_dim=32, dim_feedforward=64, nheads=4, encoder_layers=1,
                     posterior_layers=1, decoder_layers=1)
    else:
        model.update(crop_hw=[48, 48], time_embed_dim=16, keypoints=4, inference_steps=2)
        if policy == "diffusion_cnn":
            model.update(down_dims=[8, 16, 32], n_groups=4)
        else:
            model.update(n_layer=2, n_emb=16, n_head=4)
    args.recipe["checkpoints"]["keep"] = ["best_loss"]
    train(args, torch.device("cpu"))
    return Path("output") / policy / "test" / task / "best_loss.pt"


class RealContractTest(unittest.TestCase):
    def test_log_timing_separates_cached_commands(self):
        start = dict(task="sort", simulated=True, joint_units="normalized")
        events = []
        for i in range(9):
            events.append(dict(event="policy_targets", seconds=.02 if i % 8 == 0 else .001,
                               arms={"right_arm": dict(raw=[10], limited=[9 if i == 0 else 10])}))
            for arm in ("left_arm", "right_arm"):
                events.append(dict(event="command_sent", arm=arm, time=i / 30))
        report = summarize_run(start, events, 8)
        self.assertEqual(report["effective_hz"], 30)
        self.assertEqual(report["query"]["p95_ms"], 20)
        self.assertEqual(report["queued"]["count"], 7)
        self.assertEqual(report["limited_steps"], 1)

    def test_v2_returns_only_the_execution_horizon_and_resets(self):
        policy = DummyPolicy(DummyPolicyConfig())
        obs = dict(prompt=PROMPTS["lift"][0], images=dict(wrist=None, front=None),
                   state=dict(right_arm=np.zeros(6)))
        prediction = np.arange(32*6).reshape(32, 6)
        with patch("deployment.dummy_eval.load_task", return_value=(None, 8, None)), \
                patch("deployment.dummy_eval.predict", return_value=prediction):
            policy.enable_normalized()
            np.testing.assert_equal(policy.get_action(obs), prediction[:8])
            obs["prompt"] = PROMPTS["stack"][0]
            with self.assertRaises(ValueError):
                policy.get_action(obs)
            policy.reset()
            with self.assertRaises(RuntimeError):
                policy.get_action(obs)
            policy.enable_normalized()
            self.assertEqual(policy.get_action(obs).shape, (8, 6))

    def test_units_and_prompts(self):
        self.assertEqual(CONTROL_HZ, 10)
        for task in TASKS:
            for prompt in PROMPTS[task]:
                self.assertEqual(task_for(prompt, "dual_arm" if task == "sort" else "single_arm"), task)
        with self.assertRaises(ValueError):
            task_for("sort the cubes by color", "single_arm")
        with self.assertRaisesRegex(RuntimeError, "normalized"):
            DummyPolicy(DummyPolicyConfig()).get_action({})
        obs = dict(images=dict(front=3, right_wrist=2, left_wrist=1),
                   state=dict(right_arm=np.full(6, 20), left_arm=np.full(6, 10), arm=np.zeros(6)))
        frames, state = unpack("sort", obs)
        self.assertEqual(frames, [1, 2, 3])
        self.assertEqual(state.tolist(), [10]*6+[20]*6)
        obs["state"]["right_arm"][5] = -1
        with self.assertRaises(ValueError):
            unpack("sort", obs)

    def test_mask_and_event_metrics(self):
        initial_closed = np.repeat(np.array([0, 0, 3, 3, 0, 0, 3])[:, None], 6, axis=1)
        events = grip_events(initial_closed, initial_closed)
        self.assertEqual([e["expert_tick"] for e in events], [4, 6])
        target = np.repeat(np.array([3, 3, 0, 0, 3], dtype="f4")[:, None], 6, axis=1)
        predictions = np.full((2, 8, 6), 999, "f4")
        predictions[0, :5], predictions[1, 0] = target, target[4]
        row, _, events, executed = measure(target, target, predictions, 4)
        self.assertEqual([e["delay_ms"] for e in events], [0, 0])
        self.assertEqual(row["chunk_count"], 6)
        self.assertEqual(row["chunk_mae"], 0)
        self.assertGreater(row["chunk_hold_mae"], 0)
        np.testing.assert_equal(executed, target)
        self.assertTrue(inspect_episode("stack", 19, target*0, target*0, RELEASE)["excluded"])
        self.assertEqual(inspect_episode("sort", 4, target, target, RELEASE)["flags"], ["possible_intervention"])

    def test_archive_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.zip"
            with ZipFile(path, "w") as z:
                z.writestr("eai/../bad", "bad")
            with self.assertRaises(ValueError):
                unpack_zip(path, Path(tmp), "eai")


@unittest.skipUnless(importlib.util.find_spec("av") and importlib.util.find_spec("pyarrow"), "requirements-real")
class RealPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(chdir(tmp.name))
        # Restoring the entire Windows environment can drop empty Git config values.
        for key, value in (("EMBODIED_FRAME_CACHE", "cache"), ("TRACK1_DEVICE", "cpu")):
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                self.addCleanup(os.environ.pop, key, None)
            os.environ[key] = value
        self.addCleanup(load_task.cache_clear)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        fixture("dataset.zip")
        self.batch = Path("data/run02")
        convert("dataset.zip", self.batch)

    def test_aligned_windows_and_frozen_split(self):
        convert("dataset.zip", self.batch)
        cfg = ModelConfig(image_hw=(32, 32))
        split, train_set, val = datasets(self.batch, "lift", cfg)
        self.assertEqual(split["fps"], 30)
        self.assertNotIn("seed", split["train"][0])
        self.assertEqual(train_set.stats, val.stats)
        for label, ds in (("train", train_set), ("validation", val)):
            i = split[label][0]["episode_index"]
            sample = ds[4]
            self.assertAlmostEqual(float(sample["images"].mean()), (i*5+4)*10, delta=4)
            self.assertEqual(int(sample["pad"].sum()), 31)
            self.assertAlmostEqual(float(sample["action"][0, 0]*ds.stats["action_std"][0]
                                         + ds.stats["action_mean"][0]), i*20+5, places=4)
        self.assertEqual(reuse_split(self.batch, "lift", split), snapshot(self.batch, "lift"))
        wrong = deepcopy(split)
        wrong["validation"] = wrong["train"]
        with self.assertRaises(ValueError):
            datasets(self.batch, "lift", cfg, frozen=wrong)
        with (self.batch / split["train"][0]["hdf5"]).open("ab") as f:
            f.write(b"bad")
        with self.assertRaises(ValueError):
            convert("dataset.zip", self.batch)

    def test_fit_validate_and_export(self):
        for task, policy in zip(TASKS, ("act", "diffusion_transformer", "diffusion_cnn")):
            path = fit_small(task, policy)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(check_real(saved, task).state_dim, 12 if task == "sort" else 6)
            with self.assertRaisesRegex(ValueError, "simulation"):
                validate_checkpoint(saved, task, [])
            saved["protocol"]["fps"] = 10
            with self.assertRaises(ValueError):
                check_real(saved, task)
            del saved
            out = Path("report") / task
            summary = evaluate(path, self.batch, torch.device("cpu"), out, seeds=(1, 2))
            self.assertEqual(summary["metrics"]["episode_runs"], 1 if policy == "act" else 2)
            self.assertTrue((out / "report.html").is_file())
        export("test", Path("bundle"), tasks=["lift"])
        model, horizon, _ = load_task(Path("bundle"), "lift")
        self.assertEqual(horizon, 8)
        self.assertFalse(model.training)
        self.assertEqual(read_json("bundle/deployment.json")["tasks"]["lift"]["policy"], "act")
        with self.assertRaises(FileExistsError):
            export("test", Path("bundle"), tasks=["lift"])
