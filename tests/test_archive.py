"""A published download must match its checkpoint and contain all held-out episodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from evaluation.archive import package_run
from training.files import atomic_json, file_digest, read_json


class ArchiveTest(unittest.TestCase):
    def test_missing_trace_or_changed_checkpoint_preserves_the_previous_download(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            training, rollout, downloads = root / "training", root / "rollout", root / "downloads"
            training.mkdir()
            rollout.mkdir()
            (training / "best.pt").write_bytes(b"selected model")
            (training / "last.pt").write_bytes(b"resumable model")
            atomic_json(training / "recipe.json", {"training": {"epochs": 1}})
            atomic_json(training / "training_data.json", {"train": [], "validation": []})
            atomic_json(training / "runtime.json", dict(policy="diffusion_cnn", task="lift", best_epoch=1, epoch=1))
            atomic_json(training / "epoch_001.json", dict(epoch=1, training={"loss": 2}, validation={"loss": 1},
                        train_seconds=2, validation_seconds=1, train_samples_per_second=8, peak_cuda_allocated_bytes=1))
            episode = dict(seed=1000, success=False, ticks=2, reason="timeout", video_frames=3,
                           video="seed-1000-failure.mp4")
            atomic_json(rollout / "summary.json", dict(policy="diffusion_cnn", task="lift", episodes=[episode],
                        epoch=1, seed_start=1000, seed_end=1000, total=1, successes=0, success_rate=0,
                        success_by_tick=[], policy_seed=42, workers=1, max_ticks=2, hardware={},
                        inference={}, rollout_wall_seconds=1, checkpoint_sha256=file_digest(training / "best.pt")))
            for name in (episode["video"], "success_by_tick.png"):
                (rollout / name).write_bytes(b"encoded media")
            trace = rollout / "seed-1000.json"
            atomic_json(trace, dict(**episode, trace=[{"tick": 1}, {"tick": 2}]))
            package = package_run(rollout, training, downloads)
            original = file_digest(package)
            with ZipFile(package) as archive:
                self.assertEqual(archive.read("rollout/" + episode["video"]), b"encoded media")
                self.assertIn("rollout/seed-1000.json", archive.namelist())
                self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
            metadata = read_json(downloads / "records/diffusion_cnn-lift.json")
            self.assertEqual(metadata["checkpoint_bytes"]["best.pt"], len(b"selected model"))
            trace.unlink()
            with self.assertRaises(FileNotFoundError):
                package_run(rollout, training, downloads)
            (training / "best.pt").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "best checkpoint"):
                package_run(rollout, training, downloads)
            self.assertEqual(file_digest(package), original)
