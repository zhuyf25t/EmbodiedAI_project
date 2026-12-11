"""Compare the DP-CNN model and both public paths against the last pre-refactor revision."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "38fd0446deb0f56d27e034e5bb6f81ee17f54276"


def probe():
    # Run inside an isolated interpreter so absolute imports resolve to the selected revision.
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from policies.diffusion_cnn import DiffusionConfig, DiffusionPolicy

    def fingerprint(tensor):
        raw = tensor.detach().contiguous().numpy()
        return [str(raw.dtype), list(raw.shape), hashlib.sha256(raw.tobytes()).hexdigest()]

    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = DiffusionConfig()
    model = DiffusionPolicy(cfg, pretrained=False)
    model.set_normalization({name + suffix: [value] * cfg.state_dim
                             for name in ("state", "action")
                             for suffix, value in (("_min", -2.), ("_max", 3.))})
    traces = {"state": [(k, fingerprint(v)) for k, v in model.state_dict().items()],
              "protocol": model.protocol(), "steps": model.steps}
    obs = dict(images=torch.randint(256, (1, 1, 2, 3, *cfg.image_hw), dtype=torch.uint8),
               state=torch.randn(1, 1, cfg.state_dim), obs_pad=torch.zeros(1, 1, dtype=torch.bool))
    actions = torch.randn(1, cfg.chunk_size, cfg.state_dim)
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")
            torch.manual_seed(17)
            metrics = model.compute_loss({**obs, "action": actions}, generator=torch.Generator().manual_seed(7))
            traces[mode] = {k: fingerprint(v) for k, v in metrics.items()}
        noise = torch.randn(actions.shape, generator=torch.Generator().manual_seed(21))
        traces["prediction"] = fingerprint(model.predict_chunk({**obs, "action_noise": noise}))
    print(json.dumps(traces))


class DiffusionEquivalenceTest(unittest.TestCase):
    def test_original_state_loss_and_actions(self):
        def measure(directory):
            return json.loads(subprocess.check_output([sys.executable, "-I", __file__],
                                                      cwd=directory, timeout=150))

        with TemporaryDirectory() as tmp:
            archive = subprocess.check_output(["git", "archive", "--format=zip", REFERENCE, "policies"], cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(archive)) as original:
                original.extractall(tmp)
            expected = measure(tmp)
        actual = measure(ROOT)
        for key in expected:
            with self.subTest(path=key):
                self.assertEqual(actual[key], expected[key])


if __name__ == "__main__":
    probe()
