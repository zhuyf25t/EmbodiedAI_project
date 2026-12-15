"""Train ACT or DP-CNN on official Track 1 LeRobot real-world data (30 Hz, normalized units)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, RandomSampler

REPO_ROOT = Path("/root/autodl-tmp/eai_real/EmbodiedAI_project")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import TASK_SPECS, RealDataset, collate_windows, load_task_episodes, split_episodes
from policies.registry import policy_classes
from training.checkpoint import inference_checkpoint, save_checkpoint


def apply_photometric_jitter(images: torch.Tensor) -> torch.Tensor:
    """Fast vectorized GPU photometric jitter on uint8 [B, N, Cams, 3, H, W] -> uint8."""
    b = images.shape[0]
    device = images.device
    x = images.float()
    bright = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(0.88, 1.12)
    x = x * bright
    contrast = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(0.88, 1.12)
    mean_img = x.mean(dim=(-3, -2, -1), keepdim=True)
    x = (x - mean_img) * contrast + mean_img
    sat = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(0.90, 1.10)
    gray = 0.2989 * x[..., 0:1, :, :] + 0.5870 * x[..., 1:2, :, :] + 0.1140 * x[..., 2:3, :, :]
    x = (x - gray) * sat + gray
    return x.clamp(0.0, 255.0).to(torch.uint8)


def run_epoch(model, loader, device, optimizer=None, *, grad_clip=1.0, ema=None, before_update=None, augment=False):
    training = optimizer is not None
    model.train(training)
    fixed_noise = None if training else torch.Generator(device=device).manual_seed(42)
    use_amp = device.type == "cuda"
    sums, counts = {}, {}
    with torch.set_grad_enabled(training):
        for sample in loader:
            batch = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in sample.items()
            }
            if training and augment:
                batch["images"] = apply_photometric_jitter(batch["images"])
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                metrics = model.compute_loss(batch, generator=fixed_noise)
            if training:
                optimizer.zero_grad(set_to_none=True)
                metrics["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                if before_update is not None:
                    before_update()
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
            for name, weight in model.metric_weights(batch).items():
                w = weight.item() if torch.is_tensor(weight) else float(weight)
                sums[name] = sums.get(name, 0.0) + float(metrics[name].detach().item()) * w
                counts[name] = counts.get(name, 0.0) + w
    means = {name: sums[name] / counts[name] for name in sums}
    result = dict(loss=float(model.validation_loss(means)), **means)
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError(f"Non-finite epoch metric: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("act", "diffusion_cnn"), required=True)
    parser.add_argument("--task", choices=("lift", "stack", "sort"), required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=48)
    parser.add_argument("--execution-horizon", type=int, default=12)
    parser.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/eai_real/outputs"))
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = TASK_SPECS[args.task]
    cameras = spec["cameras"]
    joint_names = spec["joint_names"]
    config_class, policy_class = policy_classes(args.policy)

    if args.policy == "act":
        epochs = args.epochs or 80
        cfg = config_class(state_dim=len(joint_names), cameras=cameras, image_hw=(240, 320), chunk_size=args.chunk_size)
        lr, backbone_lr, weight_decay = 1e-4, 1e-5, 1e-4
        betas = (0.9, 0.999)
        ema_decay = None
        warmup_steps = 0
        use_cosine = False
        save_every = 25
    else:
        epochs = args.epochs or 120
        cfg = config_class(
            state_dim=len(joint_names),
            cameras=cameras,
            image_hw=(240, 320),
            crop_hw=(216, 288),
            chunk_size=args.chunk_size,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            time_embed_dim=128,
            keypoints=32,
            inference_steps=10,
            diffusion_steps=100,
        )
        lr, backbone_lr, weight_decay = 1e-4, 1e-5, 1e-6
        betas = (0.95, 0.999)
        ema_decay = 0.995
        warmup_steps = 500
        use_cosine = True
        save_every = 25

    t0 = time.time()
    episodes, skipped = load_task_episodes(args.task, image_hw=cfg.image_hw)
    train_eps, val_eps = split_episodes(episodes, val_ratio=0.15, seed=42)
    train_set = RealDataset(args.task, train_eps, cfg)
    val_set = RealDataset(args.task, val_eps, cfg, stats=train_set.stats)
    print(
        "[%s/%s] Loaded %d valid eps (skipped=%s) in %.1fs | train=%d eps (%d samples), val=%d eps (%d samples)" % (args.policy, args.task, len(episodes), skipped, time.time() - t0, len(train_eps), len(train_set), len(val_eps), len(val_set)),
        f"train={len(train_eps)} eps ({len(train_set)} samples), val={len(val_eps)} eps ({len(val_set)} samples)",
        flush=True,
    )

    out_dir = args.out_root / args.policy / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    split_info = {
        "task": args.task,
        "policy": args.policy,
        "train_episodes": [e["episode_index"] for e in train_eps],
        "val_episodes": [e["episode_index"] for e in val_eps],
        "skipped_episodes": skipped,
        "train_samples": len(train_set),
        "val_samples": len(val_set),
    }
    (out_dir / "split.json").write_text(json.dumps(split_info, indent=2))

    model = policy_class(cfg, pretrained=True).to(device)
    model.set_normalization(train_set.stats)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay)) if ema_decay else None

    schedule = {"lr": lr, "backbone_lr": backbone_lr}
    optimizer = torch.optim.AdamW(model.optimizer_groups(schedule), betas=betas, weight_decay=weight_decay)
    total_updates = epochs * math.ceil(len(train_set) / args.batch_size)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    update_index = 0

    def before_update():
        nonlocal update_index
        update_index += 1
        if not use_cosine:
            return
        if warmup_steps > 0 and update_index <= warmup_steps:
            scale = update_index / warmup_steps
        else:
            progress = (update_index - warmup_steps) / max(1, total_updates - warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group, base in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base * scale

    order = torch.Generator()
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=(device.type == "cuda"), collate_fn=collate_windows)
    if args.workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_set, sampler=RandomSampler(train_set, replacement=False, generator=order), **loader_kw)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)

    protocol = {
        "scene_version": "real-v1",
        "units": "normalized",
        "task": args.task,
        "cameras": list(cameras),
        "joint_names": list(joint_names),
        "fps": 30,
        "chunk_size": cfg.chunk_size,
        "execution_horizon": args.execution_horizon,
        "validation_episodes": split_info["val_episodes"],
        "best_by": policy_class.loss_rule,
        **model.protocol(),
    }

    best_loss = None
    best_epoch = 0
    best_l1 = None
    history = []

    for epoch in range(1, epochs + 1):
        order.manual_seed(42 + epoch)
        ep_t0 = time.time()
        tr_metrics = run_epoch(model, train_loader, device, optimizer, grad_clip=1.0, ema=ema, before_update=before_update, augment=not args.no_augment)
        val_model = ema.module if ema is not None else model
        va_metrics = run_epoch(val_model, val_loader, device)
        dt = time.time() - ep_t0

        history.append({"epoch": epoch, "train": tr_metrics, "validation": va_metrics, "seconds": round(dt, 2)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        payload = {
            "epoch": epoch,
            "policy_type": args.policy,
            "config": asdict(cfg),
            "protocol": protocol,
            "model": model.state_dict(),
            "stats": train_set.stats,
            "training_data": split_info["train_episodes"],
            "validation": va_metrics,
        }
        if ema is not None:
            payload["ema_model"] = ema.module.state_dict()
            payload["ema_updates"] = int(ema.n_averaged)

        if best_loss is None or va_metrics["loss"] < best_loss:
            best_loss = va_metrics["loss"]
            best_epoch = epoch
            save_checkpoint(out_dir / "best_loss.pt", inference_checkpoint(payload))
        if "l1" in va_metrics and (best_l1 is None or va_metrics["l1"] < best_l1):
            best_l1 = va_metrics["l1"]
            save_checkpoint(out_dir / "best_l1.pt", inference_checkpoint(payload))
        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(out_dir / f"ckpt_epoch_{epoch:03d}.pt", inference_checkpoint(payload))
        save_checkpoint(out_dir / "last.pt", inference_checkpoint(payload))

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs or epoch == best_epoch:
            extra = (" l1=%.4f" % va_metrics["l1"]) if "l1" in va_metrics else ""
            print(
                "[%s/%s] ep %03d/%d | train=%.5f val=%.5f%s best=%.5f@%d (%.1fs)" % (args.policy, args.task, epoch, epochs, tr_metrics["loss"], va_metrics["loss"], extra, best_loss, best_epoch, dt),
                flush=True,
            )


if __name__ == "__main__":
    main()
