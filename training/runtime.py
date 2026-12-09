"""Wall-clock boundaries and hardware metadata for reproducible run reports."""
from datetime import datetime, timezone
import platform
from time import perf_counter

import torch
import torchvision


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def environment(device):
    record = dict(device=str(device), python=platform.python_version(), platform=platform.platform(),
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        record.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                      compute_capability=[props.major, props.minor])
    return record
