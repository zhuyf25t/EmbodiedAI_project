"""Train a registered imitation policy on an immutable episode split."""
from dataclasses import asdict
import math
from pathlib import Path

from brains.vista.file_lock import FileLock
from contracts import CONTROL_HZ, SCENE_VERSION
from .checkpoint import inference_checkpoint, save_checkpoint
from .files import atomic_json, read_json


def run_epoch(model, loader, device, optimizer=None, *, grad_clip=1.0):
    import torch

    training = optimizer is not None
    model.train(training)
    fixed_noise = None if training else torch.Generator(device=device).manual_seed(42)
    sums, counts = {}, {}
    with torch.set_grad_enabled(training):
        for sample in loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                     for k, v in sample.items()}
            metrics = model.compute_loss(batch, generator=fixed_noise)
            if training:
                optimizer.zero_grad(set_to_none=True)
                metrics["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()
            for name, weight in model.metric_weights(batch).items():
                sums[name] = sums.get(name, 0) + metrics[name].detach().double() * weight
                counts[name] = counts.get(name, 0) + weight
    means = {name: (sums[name] / counts[name]).item() for name in sums}
    result = dict(loss=model.validation_loss(means), **means)
    if not all(math.isfinite(x) for x in result.values()):
        raise FloatingPointError(f"Non-finite epoch metric: {result}")
    return result


def datasets(batch, task, cfg, *, frozen=None):
    from demos.vista_hdf5 import Demonstrations
    from demos.split import snapshot
    split = frozen if frozen is not None else snapshot(batch, task)
    if split["task"] != task or split["scene_version"] != SCENE_VERSION:
        raise ValueError("Frozen snapshot has incompatible task or scene version")
    seeds = [r["seed"] for r in split["train"] + split["validation"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seed in frozen episode split")
    train = Demonstrations(batch, task, split["train"], cfg, stats=split.get("stats"))
    validation = Demonstrations(batch, task, split["validation"], cfg, stats=train.stats)
    return {**split, "stats": train.stats}, train, validation


def train(args, device):
    import torch
    from torch.utils.data import DataLoader
    from demos.sampling import uniform_sampler
    from demos.windows import collate_windows
    from demos.split import sensors
    from policies.registry import policy_classes
    from .checkpoint import check_standard

    if device.type != "cuda":
        raise ValueError("Training requires a CUDA device")
    batch = args.data
    if batch.parent == Path(".") and not (batch / "manifest.json").is_file():
        batch = Path("data") / batch
    if batch.name == args.task and not (batch / "manifest.json").is_file():
        batch = batch.parent
    manifest = read_json(batch / "manifest.json")
    if manifest.get("format") != "vista-batch-v1" or manifest.get("scene_version") != SCENE_VERSION:
        raise ValueError("Expected a matching VISTA batch manifest")
    out = Path("output") / args.policy / args.out / args.task
    if out.exists() and not args.resume:
        raise FileExistsError(f"Experiment already exists at {out}; use --resume or a new name")
    cameras, joints = sensors(args.task)
    config_class, policy_class = policy_classes(args.policy)
    options = dict(args.recipe["model"])
    options["image_hw"] = tuple(options["image_hw"])
    cfg = config_class(state_dim=len(joints), cameras=cameras, **options)
    schedule = args.recipe["training"]
    horizon = args.recipe["execution_horizon"]
    if type(horizon) is not int or not 1 <= horizon <= cfg.chunk_size:
        raise ValueError("execution_horizon must be within the predicted chunk")
    config = asdict(cfg)
    frozen = read_json(out / "training_data.json") if args.resume else None
    if args.split_from:
        original = read_json(args.split_from)
        frozen = {k: original[k] for k in ("batch", "task", "scene_version", "train", "validation")}
        from demos.split import snapshot
        current = snapshot(batch, args.task)
        if sorted(frozen["train"] + frozen["validation"], key=lambda r: r["seed"]) != sorted(
                current["train"] + current["validation"], key=lambda r: r["seed"]):
            raise ValueError("Requested split does not match the exported episodes")
    if frozen is not None and frozen["batch"] != manifest["name"]:
        raise ValueError("Resume requires the original batch")
    split, train_set, val_set = datasets(batch, args.task, cfg, frozen=frozen)
    protocol = dict(scene_version=SCENE_VERSION, task=args.task, cameras=list(cameras), joint_names=list(joints),
                    fps=CONTROL_HZ, chunk_size=cfg.chunk_size, execution_horizon=horizon,
                    validation_seeds=[r["seed"] for r in split["validation"]],
                    best_by=policy_class.selection_rule)
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    with FileLock(out / ".training.lock", timeout=0):
        torch.manual_seed(42)
        if not args.resume:
            atomic_json(out / "training_data.json", {**split, "batch_size": args.batch_size})
        elif split["batch_size"] != args.batch_size:
            raise ValueError("Resume requires the original batch size")
        recipe_path = out / "recipe.json"
        recipe = {**args.recipe, "policy_type": args.policy, "preprocessing": "standard",
                  "sampling": "uniform", "training": {**schedule, "batch_size": args.batch_size,
                  "workers": args.workers, "epochs": args.epochs}}
        last = out / "last.pt"
        saved = torch.load(last, map_location="cpu", weights_only=True) if args.resume and last.is_file() else None
        if saved is not None:
            check_standard(saved)
            old_protocol = {k: v for k, v in saved["protocol"].items()
                            if k not in ("policy_type", "preprocessing", "n_obs_steps")}
            old_config = config_class(**saved["config"])
            if (old_config.n_obs_steps != saved["protocol"].get("n_obs_steps", 1)
                    or saved["protocol"].get("policy_type", "act") != args.policy):
                raise ValueError("Inconsistent saved observation history")
            if (old_protocol != protocol or asdict(old_config) != config or saved["stats"] != train_set.stats
                    or saved["training_data"] != split["train"] or saved["validation_data"] != split["validation"]):
                raise ValueError("Checkpoint differs from the frozen training snapshot")
        elif args.resume and (out / "best.pt").exists():
            raise FileNotFoundError("last.pt is missing from this experiment")

        model = policy_class(cfg, pretrained=saved is None).to(device)
        model.set_normalization(train_set.stats)
        protocol.update(model.protocol())
        optimizer = torch.optim.AdamW(model.optimizer_groups(schedule), weight_decay=schedule["weight_decay"])
        if args.resume and recipe_path.exists():
            before = read_json(recipe_path)
            for key in ("lr", "backbone_lr", "weight_decay", "grad_clip"):
                if before["training"][key] != schedule[key]:
                    raise ValueError(f"Resume requires the original {key}")
        atomic_json(recipe_path, recipe)
        first, best, best_epoch = 1, math.inf, 0
        if saved is not None:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
            first = saved["epoch"] + 1
            best, best_epoch = saved["best_loss"], saved["best_epoch"]
            if best_epoch == saved["epoch"]:
                save_checkpoint(out / "best.pt", inference_checkpoint(saved))
            elif not (out / "best.pt").is_file():
                raise FileNotFoundError("Missing earlier best.pt")
            del saved

        order = torch.Generator()
        options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                       collate_fn=collate_windows)
        if args.workers:
            options.update(persistent_workers=True, prefetch_factor=1)
        train_loader = DataLoader(train_set, sampler=uniform_sampler(train_set, order),
                                  generator=torch.Generator().manual_seed(42), **options)
        val_loader = DataLoader(val_set, shuffle=False, generator=torch.Generator().manual_seed(42), **options)
        print(f"{out}: {len(split['train'])} train / {len(split['validation'])} held-out episodes", flush=True)
        for epoch in range(first, args.epochs + 1):
            order.manual_seed(42 + epoch)
            training = run_epoch(model, train_loader, device, optimizer, grad_clip=schedule["grad_clip"])
            validation = run_epoch(model, val_loader, device)
            if validation["loss"] < best:
                best, best_epoch = validation["loss"], epoch
            weights = dict(epoch=epoch, config=config, protocol=protocol, model=model.state_dict(),
                           stats=train_set.stats, training_data=split["train"], validation=validation)
            atomic_json(out / f"epoch_{epoch:03d}.json", dict(epoch=epoch, training=training, validation=validation))
            save_checkpoint(last, dict(**weights, validation_data=split["validation"], optimizer=optimizer.state_dict(),
                                       best_loss=best, best_epoch=best_epoch, rng=torch.get_rng_state(),
                                       cuda_rng=torch.cuda.get_rng_state(device)))
            if epoch == best_epoch:
                save_checkpoint(out / "best.pt", weights)
            print(f"epoch {epoch}/{args.epochs}  train {training['loss']:.5f}  "
                  f"val {validation['loss']:.5f}  best {best:.5f} (epoch {best_epoch})", flush=True)
