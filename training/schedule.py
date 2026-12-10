"""One-indexed optimizer steps. The final scheduled update reaches zero."""
import math


def learning_rate_factor(step, total, warmup, schedule):
    if schedule is None:
        return 1.
    if schedule != "cosine" or warmup < 0 or not 1 <= step <= total:
        raise ValueError("Invalid optimizer-step schedule")
    if warmup and step <= warmup:
        return step / warmup
    progress = (step - max(1,warmup)) / max(1,total - max(1,warmup))
    return .5 * (1 + math.cos(math.pi * progress))
