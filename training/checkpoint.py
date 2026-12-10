import os


def save_checkpoint(path, value):
    import torch
    temp = path.with_suffix(".tmp")
    try:
        torch.save(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def inference_checkpoint(saved):
    weights = {key: saved[key] for key in (
        "epoch", "config", "protocol", "model", "stats", "training_data", "validation")}
    if "ema_model" in saved:
        weights["model"] = saved["ema_model"]
    if "preprocessing" in saved:
        weights["preprocessing"] = saved["preprocessing"]
    return weights


def check_standard(saved):
    protocol = saved["protocol"]
    if any(v != "standard" for v in (saved.get("preprocessing", "standard"),
                                      protocol.get("preprocessing", "standard"))):
        raise ValueError("This checkpoint requires nonstandard preprocessing (e.g. crop-front). "
                         "Use a full-frame standard checkpoint for this pipeline.")
    if protocol.get("policy_type", "act") != saved.get("policy_type", protocol.get("policy_type", "act")):
        raise ValueError("Inconsistent checkpoint policy type")


def validate_checkpoint(saved):
    import numpy as np
    from policies.registry import policy_classes

    protocol = saved["protocol"]
    config_class, _ = policy_classes(protocol.get("policy_type", saved.get("policy_type", "act")))
    check_standard(saved)
    cfg = config_class(**saved["config"])
    cameras, joints = tuple(protocol["cameras"]), tuple(protocol["joint_names"])
    horizon = protocol["execution_horizon"]
    if (protocol.get("n_obs_steps", 1) != cfg.n_obs_steps
            or tuple(protocol["cameras"]) != cameras or tuple(cfg.cameras) != cameras
            or tuple(protocol["joint_names"]) != joints or cfg.state_dim != len(joints)
            or protocol["fps"] <= 0 or cfg.chunk_size != protocol["chunk_size"]
            or type(horizon) is not int or not 1 <= horizon <= cfg.chunk_size):
        raise ValueError("Checkpoint and environment protocols differ")
    minmax = getattr(cfg, "normalization", "zscore") == "minmax"
    keys = ("state_min","state_max","action_min","action_max") if minmax else ("state_mean", "state_std", "action_mean", "action_std")
    for key in keys:
        value = np.asarray(saved["stats"][key])
        if value.shape != (len(joints),) or not np.isfinite(value).all() or (key.endswith("_std") and np.any(value <= 0)):
            raise ValueError(f"Invalid checkpoint normalization: {key}")
    if minmax and any(np.any(np.asarray(saved["stats"][k+"_max"]) < saved["stats"][k+"_min"]) for k in ("state","action")):
        raise ValueError("Invalid checkpoint minmax range")
    return cfg


def load_policy(saved, device):
    from policies.registry import policy_classes

    cfg = validate_checkpoint(saved)
    name = saved["protocol"].get("policy_type", saved.get("policy_type", "act"))
    _, policy_class = policy_classes(name)
    model = policy_class(cfg, pretrained=False)
    for key, value in model.protocol().items():
        if key in saved["protocol"] and saved["protocol"][key] != value:
            raise ValueError(f"Inconsistent checkpoint protocol: {key}")
    model.load_state_dict(saved.get("ema_model", saved["model"]))
    model.set_normalization(saved["stats"])
    return model.to(device).eval()
