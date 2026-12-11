"""A partial comparison must use completed runs, identical membership and matched statistics."""
from contextlib import chdir
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.report import report
from training.files import atomic_json


class PolicyReportTest(unittest.TestCase):
    def test_completed_subset_and_matching(self):
        with TemporaryDirectory() as tmp, chdir(tmp), patch("matplotlib.figure.Figure.savefig"):
            def record(name, mode, stats, train=1, done=True):
                folder = Path("output") / name / "trial/lift"
                (folder / "sim_val").mkdir(parents=True, exist_ok=True)
                atomic_json(folder / "training_data.json", dict(train=[train], validation=[2], stats=stats))
                atomic_json(folder / "recipe.json", dict(model=dict(normalization=mode), training=dict(epochs=1),
                                                       checkpoints=dict(every=1)))
                atomic_json(folder / "runtime.json", dict(epoch=int(done), best_epoch=1, best_score=.1,
                            timing=dict(train_seconds=1, validation_seconds=1, wall_seconds=3)))
                atomic_json(folder / "epoch_001.json", dict(epoch=1, training=dict(loss=.2), validation=dict(loss=.1),
                            train_seconds=1, validation_seconds=1, peak_cuda_allocated_bytes=0))
                atomic_json(folder / "sim_val/selection.json", dict(rollout_best=dict(epoch=1)))
                atomic_json(folder / "sim_val/epoch_001.json", dict(epoch=1, successes=1, total=1, success_rate=1,
                            mean_success_ticks=1, rollout_wall_seconds=1))

            def policies():
                report("trial", "lift", "diffusion_transformer")
                with Path("output/eval/trial/reports/lift/summary.csv").open(encoding="utf8") as stream:
                    return [r["policy"] for r in csv.DictReader(stream)]

            record("diffusion_transformer", "minmax", {"min": 0})
            self.assertEqual(policies(), ["diffusion_transformer"])
            record("act", "zscore", {"mean": 3})
            record("diffusion_cnn", "minmax", {"min": 1}, done=False)
            self.assertEqual(policies(), ["act", "diffusion_transformer"])
            record("diffusion_cnn", "minmax", {"min": 1})
            with self.assertRaisesRegex(ValueError, "normalization"):
                policies()
            record("diffusion_cnn", "minmax", {"min": 0})
            self.assertEqual(policies(), ["act", "diffusion_cnn", "diffusion_transformer"])
            record("act", "zscore", {"mean": 3}, train=3)
            with self.assertRaisesRegex(ValueError, "training data"):
                policies()
