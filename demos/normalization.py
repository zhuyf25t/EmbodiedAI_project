import numpy as np


def normalize_episodes(states, actions, stats=None):
    result = {} if stats is None else stats
    for name, arrays in (("state", states), ("action", actions)):
        if stats is None:
            joined = np.concatenate(arrays, axis=0)
            result[name + "_mean"] = joined.mean(axis=0).tolist()
            result[name + "_std"] = joined.std(axis=0).clip(.01).tolist()
        for values in arrays:
            values -= np.asarray(result[name + "_mean"], dtype=np.float32)
            values /= np.asarray(result[name + "_std"], dtype=np.float32)

    return result
