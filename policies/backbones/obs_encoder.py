"""Independent pretrained camera encoders and spatial keypoints."""
import torch
from torch import nn
from .resnet import camera_backbone


def crop_images(images, size, training):
    b, n, cams, _, h, w = images.shape
    ch, cw = size
    if not (0 < ch <= h and 0 < cw <= w):
        raise ValueError("crop_hw must fit the resized image")
    if not training:
        y, x = (h-ch)//2, (w-cw)//2
        return images[..., y:y+ch, x:x+cw]
    # One offset per sample and camera, shared across its observed history.
    shape = (b, 1, cams, 1, 1)
    device = images.device
    y = torch.randint(h-ch+1, shape, device=device) + torch.arange(ch, device=device)[:, None]
    x = torch.randint(w-cw+1, shape, device=device) + torch.arange(cw, device=device)
    frames = images.permute(0,1,2,4,5,3).reshape(-1,h,w,3)
    i = torch.arange(b*n*cams, device=device).reshape(b,n,cams,1,1)
    return frames[i,y,x].permute(0,1,2,5,3,4)


class CameraEncoder(nn.Module):
    def __init__(self, keypoints, pretrained):
        super().__init__()
        self.backbone = camera_backbone(pretrained)
        self.heatmaps = nn.Conv2d(512, keypoints, 1)
        self.project = nn.Linear(2*keypoints, 64)

    def forward(self, rgb):
        maps = self.heatmaps(self.backbone(rgb))
        h, w = maps.shape[-2:]
        p = maps.flatten(2).softmax(-1).reshape_as(maps)
        xs = torch.linspace(-1, 1, w, device=maps.device, dtype=maps.dtype)
        ys = torch.linspace(-1, 1, h, device=maps.device, dtype=maps.dtype)
        xy = torch.stack((p.sum(-2) @ xs, p.sum(-1) @ ys), dim=-1)
        return self.project(xy.flatten(1))


class ObservationEncoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__()
        self.cfg = cfg
        self.cameras = nn.ModuleList(CameraEncoder(cfg.keypoints, pretrained) for _ in cfg.cameras)
        self.output_dim = cfg.n_obs_steps * (64*len(cfg.cameras) + cfg.state_dim)
        self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self, images, state, history_padding=None):
        b,n = state.shape[:2]
        cfg = self.cfg
        if state.shape != (b,cfg.n_obs_steps,cfg.state_dim) or images.shape != (b,n,len(self.cameras),3,*cfg.image_hw):
            raise ValueError("Observation disagrees with checkpoint sensors or dimensions")
        pixels = crop_images(images, cfg.crop_hw, self.training)
        views = []
        for i, camera in enumerate(self.cameras):
            rgb = (pixels[:,:,i].flatten(0,1).float()/255 - self.mean)/self.std
            views.append(camera(rgb).reshape(b,n,64))
        features = torch.cat([*views,state], dim=-1)
        if history_padding is not None:
            features = features.masked_fill(history_padding.unsqueeze(-1), 0)
        return features.flatten(1)
