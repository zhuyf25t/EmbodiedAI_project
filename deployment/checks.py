"""Reject incompatible units, simulated data and resume checkpoints before inference."""
from demos.real_protocol import real_sensors, require_real
from training.checkpoint import validate_checkpoint


def check_real(saved, task):
    p = saved["protocol"]
    require_real(p)
    if "optimizer" in saved or "ema_model" in saved:
        raise ValueError("Use an inference checkpoint such as best_loss.pt, not last.pt")
    cfg = validate_checkpoint(saved)
    cams, joints = real_sensors(task)
    if (p["task"] != task or tuple(p["cameras"]) != cams or tuple(p["joint_names"]) != joints
            or cfg.n_obs_steps != 1 or p.get("n_obs_steps") != 1 or not p.get("manifest_sha256")
            or not p.get("validation_episodes") or not p.get("policy_type")):
        raise ValueError(f"Incompatible V2 protocol for {task}")
    train = [row["episode_index"] for row in saved["training_data"]]
    ids = train + p["validation_episodes"]
    if not train or len(ids) != len(set(ids)):
        raise ValueError("Empty or overlapping real split")
    return cfg
