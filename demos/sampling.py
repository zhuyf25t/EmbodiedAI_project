"""One uniformly shuffled visit to each control tick per training epoch."""
from torch.utils.data import RandomSampler


def uniform_sampler(dataset, generator):
    return RandomSampler(dataset, replacement=False, generator=generator)
