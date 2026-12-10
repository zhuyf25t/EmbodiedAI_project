from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from evaluation.sweep import assess
from evaluation.select import select
from training.files import file_digest


class SweepTest(unittest.TestCase):
    def test_resume_and_ties(self):
        with TemporaryDirectory() as root:
            run = Path(root)
            protocol = {"episodes": 100}
            def simulate(path, task, spec, device=None):
                epoch = int(path.stem[-3:])
                return dict(task=task, policy="act", epoch=epoch, checkpoint=path.name, total=100, successes=7,
                            checkpoint_sha256=file_digest(path), seed_start=500, seed_end=599, max_ticks=1000,
                            success_rate=.07, mean_success_ticks=20 if epoch==5 else 19,
                            median_success_ticks=18, rollout_wall_seconds=2., val_loss=.12, evaluation_protocol=spec)
            with patch("evaluation.sweep.evaluate_checkpoint", side_effect=simulate) as run_eval:
                for epoch in (5,10,15):
                    path = run / f"ckpt_epoch_{epoch:03d}.pt"
                    path.write_bytes(bytes([epoch]))
                    assess(path, "lift", protocol)
                    assess(path, "lift", protocol)
                self.assertEqual(run_eval.call_count, 3)
                self.assertEqual(select(run)["epoch"], 10)
                self.assertEqual(len((run/"sim_val/val_rollout.csv").read_text().splitlines()),4)
