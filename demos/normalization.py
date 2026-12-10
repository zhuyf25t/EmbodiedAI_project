import numpy as np


def normalize_episodes(states, actions, stats=None, mode="zscore"):
    result = {} if stats is None else stats
    for name, arrays in (("state", states), ("action", actions)):
        if mode == "minmax":
            if stats is None:
                joined = np.concatenate(arrays, axis=0)
                result[name+"_min"] = joined.min(axis=0).tolist()
                result[name+"_max"] = joined.max(axis=0).tolist()
            lo, hi = (np.asarray(result[name+k],np.float32) for k in ("_min","_max"))
            span = hi-lo
            center = lo + span/2
            scale = np.where(span < 1e-4, np.float32(1), span/2)
            for values in arrays:
                values -= center
                values /= scale
            continue
        if mode != "zscore":
            raise ValueError(f"Unsupported normalization: {mode}")
        if stats is None:
            joined = np.concatenate(arrays, axis=0)
            result[name + "_mean"] = joined.mean(axis=0).tolist()
            result[name + "_std"] = joined.std(axis=0).clip(.01).tolist()
        for values in arrays:
            values -= np.asarray(result[name + "_mean"], dtype=np.float32)
            values /= np.asarray(result[name + "_std"], dtype=np.float32)

    return result
