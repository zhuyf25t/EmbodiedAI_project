"""Closed-loop validation with held-out simulation seeds for generative policies."""
from evaluation.metrics import summary
from evaluation.runner import SimPool


def selection_seeds(options, split):
    for key in ("interval", "episodes", "max_ticks", "workers"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"Invalid selection {key}")
    start = options["seed_start"]
    if type(start) is not int or start < 0:
        raise ValueError("Invalid selection seed_start")
    seeds = list(range(start, start + options["episodes"]))
    excluded = {row["seed"] for row in split["train"] + split["validation"]}
    if excluded.intersection(seeds) or set(seeds).intersection(range(1000, 1100)):
        raise ValueError("Selection seeds overlap the demonstrations or default final test seeds")
    return seeds


def closed_loop_validation(model, task, seeds, device, horizon, options):
    workers = min(len(seeds), options["workers"])
    with SimPool(workers, model.cfg.image_hw, task, None, n_obs_steps=model.cfg.n_obs_steps,
                 max_ticks=options["max_ticks"]) as pool:
        episodes = pool.evaluate(model, seeds, device, horizon, policy_seed=42)
    return dict(**summary(episodes, max_ticks=options["max_ticks"]), max_ticks=options["max_ticks"],
                policy_seed=42, inference=pool.inference)
