from pathlib import Path
import torch
from contracts import SCENE_VERSION
from demos.split import snapshot
from tests.test_act_training import add_episode
from policies.registry import policy_classes


def model_for(policy="diffusion_cnn",task="lift",**changes):
    config,cls=policy_classes(policy)
    opts=dict(image_hw=(64,64),crop_hw=(48,48),time_embed_dim=16,chunk_size=8,keypoints=4,n_obs_steps=1)
    if policy == "diffusion_transformer":
        opts.update(n_layer=2, n_emb=16, n_head=4)
    else:
        opts.update(down_dims=(8,16,32), n_groups=4)
    opts.update(changes)
    if task=="sort":
        opts.update(state_dim=12,cameras=("left_wrist","right_wrist","front"))
    return cls(config(**opts),pretrained=False)


def make_batch(folder):
    batch=Path(folder)/"data/run"
    manifest=dict(format="vista-batch-v1",name="run",scene_version=SCENE_VERSION,tasks={})
    for s in range(5):
        add_episode(batch,"lift",s,manifest)
    return batch,snapshot(batch,"lift")
