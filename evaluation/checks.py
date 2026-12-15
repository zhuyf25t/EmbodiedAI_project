from contracts import CONTROL_HZ, SCENE_VERSION
from demos.split import sensors
from training.checkpoint import validate_checkpoint as validate_weights


def validate_checkpoint(saved, task, seeds):
    if saved["protocol"].get("domain", "sim") != "sim":
        raise ValueError("Real checkpoints cannot run in the simulation protocol")
    cfg = validate_weights(saved)
    protocol = saved["protocol"]
    cameras, joints = sensors(task)
    if (protocol["scene_version"] != SCENE_VERSION or protocol["task"] != task
            or tuple(cfg.cameras) != cameras or tuple(protocol["joint_names"]) != joints
            or protocol["fps"] != CONTROL_HZ):
        raise ValueError("Checkpoint and simulation protocols differ")
    excluded = {row["seed"] for row in saved["training_data"]}
    excluded.update(protocol["validation_seeds"])
    excluded.update(protocol.get("selection_seeds", []))
    overlap = sorted(excluded.intersection(seeds))
    if overlap:
        raise ValueError(f"Evaluation seeds overlap training or validation: {overlap}")
    return cfg
