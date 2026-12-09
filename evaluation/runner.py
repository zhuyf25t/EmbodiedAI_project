"""Independent simulation processes share one batched inference model."""
from contextlib import AbstractContextManager
import multiprocessing as mp

import numpy as np

EXECUTION_HORIZON = 8


class SimPool(AbstractContextManager):
    def __init__(self, workers, image_hw, task, directory, *, n_obs_steps=1, max_ticks=None):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers, self.image_hw = workers, image_hw
        self.task, self.directory = task, directory
        self.n_obs_steps, self.max_ticks = n_obs_steps, max_ticks
        self.slots = []

    def __enter__(self):
        from .sim_worker import run_worker
        ctx = mp.get_context("spawn")
        try:
            for _ in range(self.workers):
                parent, child = ctx.Pipe()
                args = (child, self.task, self.image_hw, self.directory, self.n_obs_steps, self.max_ticks)
                proc = ctx.Process(target=run_worker, args=args)
                proc.start()
                child.close()
                self.slots.append((parent, proc))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for pipe, _ in self.slots:
            try:
                pipe.send(("close", None))
            except (EOFError, OSError):
                pass
            pipe.close()
        for _, proc in self.slots:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self.slots.clear()

    def evaluate(self, model, seeds, device, horizon=EXECUTION_HORIZON):
        import torch

        seeds = list(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Evaluation needs distinct seeds")
        model.eval()
        results = []
        upcoming = iter(seeds)
        active = {}

        def assign(slot):
            seed = next(upcoming, None)
            if seed is not None:
                self.slots[slot][0].send(("reset", seed))
                active[slot] = seed

        for slot in range(min(len(self.slots), len(seeds))):
            assign(slot)
        with torch.inference_mode():
            while active:
                inputs = {}
                for slot, seed in list(active.items()):
                    try:
                        status, response = self.slots[slot][0].recv()
                    except (EOFError, OSError) as error:
                        raise RuntimeError(f"Simulation process stopped during seed {seed}") from error
                    if status != "ok":
                        raise RuntimeError(f"Simulation failed for seed {seed}: {response}")
                    obs, result = response
                    if result is None:
                        inputs[slot] = obs
                    else:
                        if result["seed"] != seed:
                            raise RuntimeError("Worker returned a different seed")
                        results.append(result)
                        print(f"{len(results)}/{len(seeds)}  seed {seed}  {result['reason']}", flush=True)
                        del active[slot]
                        assign(slot)
                if inputs:
                    observations = list(inputs.values())
                    batch = {k: torch.as_tensor(np.stack([obs[k] for obs in observations]), device=device)
                             for k in ("images", "state", "obs_pad")}
                    for k in ("task", "prompt"):
                        batch[k] = [obs[k] for obs in observations]
                    chunk = model.predict_chunk(batch)
                    if chunk.shape != (len(observations), model.cfg.chunk_size, model.cfg.state_dim):
                        raise ValueError("Policy returned an invalid joint-target chunk")
                    targets = chunk[:, :horizon]
                    for slot, target in zip(inputs, targets.cpu().numpy(), strict=True):
                        self.slots[slot][0].send(("advance", target))
        by_seed = {e["seed"]: e for e in results}
        if len(results) != len(seeds) or set(by_seed) != set(seeds):
            raise RuntimeError("Incomplete evaluation")
        return [by_seed[s] for s in seeds]
