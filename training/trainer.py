"""Train a registered imitation policy on an immutable episode split."""
from dataclasses import asdict
import math
from pathlib import Path

from brains.vista.file_lock import FileLock
from contracts import CONTROL_HZ, SCENE_VERSION
from .checkpoint import inference_checkpoint, save_checkpoint
from .files import atomic_json, read_json
from .runtime import environment, timestamp, utc_now


def run_epoch(model, loader, device, optimizer=None, *, grad_clip=1.0, ema=None,
              grad_accum=1, before_update=None):
    import torch

    training = optimizer is not None
    model.train(training)
    fixed_noise = None if training else torch.Generator(device=device).manual_seed(42)
    sums, counts = {}, {}
    with torch.set_grad_enabled(training):
        examples = 0
        for i, sample in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                     for k, v in sample.items()}
            metrics = model.compute_loss(batch, generator=fixed_noise)
            if training:
                if i % grad_accum == 0:
                    optimizer.zero_grad(set_to_none=True)
                    examples = 0
                size = len(batch["state"])
                examples += size
                loss = metrics["loss"] if grad_accum == 1 else metrics["loss"] * size
                loss.backward()
                if (i+1) % grad_accum == 0 or i+1 == len(loader):
                    if grad_accum > 1:
                        for param in model.parameters():
                            if param.grad is not None:
                                param.grad.div_(examples)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                    if before_update is not None:
                        before_update()
                    optimizer.step()
                    if ema is not None:
                        ema.update_parameters(model)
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


def train(args, device, on_checkpoint=None):
    import torch
    from torch.utils.data import DataLoader
    from demos.sampling import uniform_sampler
    from demos.windows import collate_windows
    from demos.split import sensors
    from policies.registry import policy_classes
    from .checkpoint import check_standard

    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    started = timestamp(device)
    started_utc = utc_now()
    hardware = environment(device)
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
    options = dict(args.recipe["model"])
    config_class, policy_class = policy_classes(args.policy)
    options["image_hw"] = tuple(options["image_hw"])
    cfg = config_class(state_dim=len(joints), cameras=cameras, **options)
    schedule = args.recipe["training"]
    accum = schedule.get("grad_accum", 1)
    if type(accum) is not int or accum < 1:
        raise ValueError("grad_accum must be a positive integer")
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
                    best_by=policy_class.loss_rule)
    plan = args.recipe.get("checkpoints", {"keep": ["last", "best_loss"], "every": 5})
    keep = plan["keep"]
    interval = plan.get("every")
    if (not isinstance(keep, list) or not keep or len(set(keep)) != len(keep)
            or set(keep) - {"last", "best_loss", "every"}
            or ("every" in keep and (type(interval) is not int or interval < 1))):
        raise ValueError("Invalid checkpoint configuration")
    if getattr(policy_class, "samples_action_noise", False) and not schedule.get("ema_decay"):
        raise ValueError("Diffusion policies require EMA weights for validation and deployment")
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
        identity = Path("ops/source.json")
        if identity.is_file():
            source = read_json(identity)
            recipe["code_revision"] = source["base_commit"]
            recipe["source_archive_sha256"] = source["tar_sha256"]
        last = out / "last.pt"
        saved = torch.load(last, map_location="cpu", weights_only=True) if args.resume and last.is_file() else None
        pretrained = args.recipe.get("pretrained_backbone", not args.no_pretrained)
        recipe["pretrained_backbone"] = pretrained
        model = policy_class(cfg, pretrained=pretrained and saved is None).to(device)
        model.set_normalization(train_set.stats)
        protocol.update(model.protocol())
        if saved is not None:
            check_standard(saved)
            old_protocol = {"policy_type": "act", "preprocessing": "standard", "n_obs_steps": 1,
                            **saved["protocol"]}
            old_config = config_class(**saved["config"])
            if (old_config.n_obs_steps != saved["protocol"].get("n_obs_steps", 1)
                    or saved["protocol"].get("policy_type", "act") != args.policy):
                raise ValueError("Inconsistent saved observation history")
            if (old_protocol != protocol or asdict(old_config) != config or saved["stats"] != train_set.stats
                    or saved["training_data"] != split["train"] or saved["validation_data"] != split["validation"]):
                raise ValueError("Checkpoint differs from the frozen training snapshot")
        elif args.resume:
            raise FileNotFoundError("last.pt is missing from this experiment")

        decay = schedule.get("ema_decay")
        if decay is not None and not 0 < decay < 1:
            raise ValueError("ema_decay must be between 0 and 1")
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay)) if decay is not None else None
        optimizer = torch.optim.AdamW(model.optimizer_groups(schedule), weight_decay=schedule["weight_decay"],
                                      betas=tuple(schedule.get("betas", (.9,.999))))
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        updates_per_epoch = math.ceil(math.ceil(len(train_set) / args.batch_size) / accum)
        total_updates = args.epochs * updates_per_epoch
        update_index = 0
        def before_update():
            from .schedule import learning_rate_factor
            nonlocal update_index
            update_index += 1
            factor = learning_rate_factor(update_index, total_updates, schedule.get("warmup_steps",0),
                                          schedule.get("lr_schedule"))
            for group, lr in zip(optimizer.param_groups,base_lrs):
                group["lr"] = lr * factor
        if args.resume and recipe_path.exists():
            before = read_json(recipe_path)
            if before.get("checkpoints", plan) != plan:
                raise ValueError("Resume requires the same checkpoint settings")
            for key in ("lr", "backbone_lr", "weight_decay", "grad_clip", "ema_decay",
                        "betas", "grad_accum", "warmup_steps", "lr_schedule", "encoder_weight_decay"):
                if before["training"].get(key) != schedule.get(key):
                    raise ValueError(f"Resume requires the original {key}")
        atomic_json(recipe_path, recipe)
        def write_runtime(epoch, best_epoch, best, timing, train_seconds, peak):
            atomic_json(out / "runtime.json", dict(policy=args.policy, task=args.task, epoch=epoch, best_epoch=best_epoch,
                       best_score=best, best_by=protocol["best_by"],
                       timing=timing, hardware=hardware, session_start_utc=started_utc, updated_utc=utc_now(),
                       batch_size=args.batch_size, training_ticks=len(train_set), validation_ticks=len(val_set),
                       train_seed=42, epoch_train_seconds=train_seconds, peak_cuda_allocated_bytes=peak))

        first, best, best_epoch = 1, None, 0
        timing = dict(first_timed_epoch=1, train_seconds=0., validation_seconds=0., wall_seconds=0.)
        if saved is not None:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            update_index = saved.get("optimizer_step", saved["epoch"] * updates_per_epoch)
            torch.set_rng_state(saved["rng"])
            if device.type == "cuda" and saved.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"], device)
            if ema is not None:
                ema.module.load_state_dict(saved["ema_model"])
                ema.n_averaged.fill_(saved["ema_updates"])
            first = saved["epoch"] + 1
            best = saved.get("best_score", saved.get("best_loss"))
            best_epoch = saved["best_epoch"]
            if "best_loss" in keep and best_epoch == saved["epoch"]:
                save_checkpoint(out / "best_loss.pt", inference_checkpoint(saved))
            if "best_loss" in keep and not (out / "best_loss.pt").is_file():
                raise FileNotFoundError("Missing earlier best_loss.pt")
            if "every" in keep and (saved["epoch"] % interval == 0 or saved["epoch"] == args.epochs):
                candidate = out / f"ckpt_epoch_{saved['epoch']:03d}.pt"
                if not candidate.is_file():
                    save_checkpoint(candidate, inference_checkpoint(saved))
                if on_checkpoint:
                    on_checkpoint(candidate, saved["epoch"], dict(validation=saved["validation"],
                                  policy_type=args.policy, task=args.task))
            timing = saved.get("timing", {**timing, "first_timed_epoch": first})
            runtime_file = out / "runtime.json"
            if runtime_file.exists():
                previous = read_json(runtime_file)
                if previous["epoch"] == saved["epoch"]:
                    timing = previous["timing"]
            if not runtime_file.exists() or read_json(runtime_file)["epoch"] != saved["epoch"]:
                epoch_log = read_json(out / f"epoch_{saved['epoch']:03d}.json")
                write_runtime(saved["epoch"], best_epoch, best, timing, epoch_log["train_seconds"],
                              epoch_log["peak_cuda_allocated_bytes"])
            del saved

        previous_wall = timing["wall_seconds"]
        order = torch.Generator()
        options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                       collate_fn=collate_windows)
        if args.workers:
            options.update(persistent_workers=True, prefetch_factor=1)
        train_loader = DataLoader(train_set, sampler=uniform_sampler(train_set, order),
                                  generator=torch.Generator().manual_seed(42), **options)
        val_loader = DataLoader(val_set, shuffle=False, generator=torch.Generator().manual_seed(42), **options)
        print(f"{out}: {len(split['train'])} train / {len(split['validation'])} held-out episodes", flush=True)
        for epoch in range(first, args.epochs + 1):
            order.manual_seed(42 + epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            begin = timestamp(device)
            training = run_epoch(model, train_loader, device, optimizer, grad_clip=schedule["grad_clip"], ema=ema,
                                 grad_accum=accum, before_update=before_update)
            trained = timestamp(device)
            validation_model = ema.module if ema is not None else model
            validation = run_epoch(validation_model, val_loader, device)
            validated = timestamp(device)
            train_seconds, validation_seconds = trained - begin, validated - trained
            timing["train_seconds"] += train_seconds
            timing["validation_seconds"] += validation_seconds
            if best is None or validation["loss"] < best:
                best, best_epoch = validation["loss"], epoch
            timing["wall_seconds"] = previous_wall + validated - started
            weights = dict(epoch=epoch, config=config, protocol=protocol, model=model.state_dict(),
                           stats=train_set.stats, training_data=split["train"], validation=validation)
            if ema is not None:
                weights.update(ema_model=ema.module.state_dict(), ema_updates=int(ema.n_averaged))
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            epoch_record = dict(epoch=epoch, optimizer_step=update_index, learning_rates=[g["lr"] for g in optimizer.param_groups],
                                training=training, validation=validation, train_seconds=train_seconds,
                                validation_seconds=validation_seconds, train_samples_per_second=len(train_set)/train_seconds,
                                peak_cuda_allocated_bytes=peak, hardware=hardware)
            atomic_json(out / f"epoch_{epoch:03d}.json", epoch_record)
            weights["best_loss"] = best
            if "last" in keep:
                save_checkpoint(last, dict(**weights, validation_data=split["validation"], optimizer=optimizer.state_dict(), optimizer_step=update_index,
                                           best_score=best, best_epoch=best_epoch, rng=torch.get_rng_state(), timing=timing,
                                           cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            if "best_loss" in keep and epoch == best_epoch:
                save_checkpoint(out / "best_loss.pt", inference_checkpoint(weights))
            if "every" in keep and (epoch % interval == 0 or epoch == args.epochs):
                candidate = out / f"ckpt_epoch_{epoch:03d}.pt"
                save_checkpoint(candidate, inference_checkpoint(weights))
                if on_checkpoint:
                    on_checkpoint(candidate, epoch, dict(validation=validation, task=args.task, policy_type=args.policy))
            timing["wall_seconds"] = previous_wall + timestamp(device) - started
            write_runtime(epoch, best_epoch, best, timing, train_seconds, peak)
            print(f"epoch {epoch}/{args.epochs}  train {training['loss']:.5f}  "
                  f"val {validation['loss']:.5f}  best score {best} (epoch {best_epoch})  "
                  f"train {train_seconds:.1f}s  val {validation_seconds:.1f}s", flush=True)
