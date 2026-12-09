"""Compare two small CPU optimization epochs on real Lift frames with commit 9fcaf32."""
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch
from torch.utils.data import DataLoader, Subset

from demos.split import snapshot
from demos.vista_hdf5 import Demonstrations
from demos.windows import collate_windows
from policies.act.policy import ACT, ModelConfig
from training.trainer import run_epoch


def probe(model_type, config_type, dataset_type, epoch_fn, collate=None):
    batch = Path("data/run01")
    split = snapshot(batch, "lift")
    cfg = config_type()
    train = dataset_type(batch, "lift", split["train"][:1], cfg)
    val = dataset_type(batch, "lift", split["validation"][:1], cfg, stats=train.stats)
    train_loader = DataLoader(Subset(train, [0, 8, 16, len(train)-1]), batch_size=2, collate_fn=collate)
    val_loader = DataLoader(Subset(val, [1, len(val)-1]), batch_size=2, collate_fn=collate)

    torch.manual_seed(42)
    model = model_type(cfg, pretrained=False)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": 1e-4},
    ], weight_decay=1e-4)
    results = []
    for _ in range(2):
        results.append(epoch_fn(model, train_loader, torch.device("cpu"), optimizer))
        results.append(epoch_fn(model, val_loader, torch.device("cpu")))
    return results


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        archive = subprocess.check_output(["git", "archive", "--format=zip", "9fcaf32", "act"])
        with zipfile.ZipFile(io.BytesIO(archive)) as src:
            src.extractall(root)
        (root / "act").rename(root / "reference_act")
        sys.path.insert(0, directory)
        try:
            from reference_act.data import Demonstrations as OldDataset
            from reference_act.model import ACT as OldACT, ModelConfig as OldConfig
            from reference_act.train import run_epoch as old_epoch
            reference = probe(OldACT, OldConfig, OldDataset, old_epoch)
        finally:
            sys.path.remove(directory)
    actual = probe(ACT, ModelConfig, Demonstrations, run_epoch, collate_windows)
    difference = max(abs(a[k] - b[k]) for a, b in zip(reference, actual, strict=True) for k in a)
    print(f"Two CPU epochs: max training/validation loss, L1 and KL difference = {difference:.12g}")
    if difference > 1e-6:
        raise SystemExit("Training equivalence check failed")


if __name__ == "__main__":
    main()
