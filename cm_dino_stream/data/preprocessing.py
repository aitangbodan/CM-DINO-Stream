"""Image, mask and label loading plus fixed-scale ROI preprocessing (Criterion 1)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_image(path: str | Path, to_normalized: bool = True) -> torch.Tensor:
    """Load an RGB image as float tensor [3,H,W] in [0,1] or ImageNet-normalized."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    if to_normalized:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.squeeze(0)


def load_mask(path: str | Path, size: Tuple[int, int] | None = None) -> torch.Tensor:
    """Load a binary water mask as float tensor [1,h,w] with values {0,1}."""
    m = Image.open(path).convert("L")
    arr = (np.asarray(m, dtype=np.float32) > 127).astype(np.float32)
    t = torch.from_numpy(arr)[None, None]
    if size is not None and tuple(t.shape[-2:]) != tuple(size):
        t = F.interpolate(t, size=size, mode="nearest")
    return t.squeeze(0)


def load_label(path: str | Path) -> torch.Tensor:
    """Load velocity label [2,h,w] from .npy (accepts [2,h,w] or [h,w,2])."""
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 2 and arr.shape[0] != 2:
        arr = np.transpose(arr, (2, 0, 1))
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError(f"Velocity label must have shape [2,h,w], got {arr.shape}: {path}")
    return torch.from_numpy(arr)


def center_crop_or_pad(img: torch.Tensor, size: int) -> torch.Tensor:
    """Deterministic fixed-size ROI transform (Criterion 1; no random rescaling)."""
    c, h, w = img.shape
    if h == size and w == size:
        return img
    pad_h = max(0, size - h)
    pad_w = max(0, size - w)
    if pad_h or pad_w:
        img = F.pad(img, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), mode="replicate")
        _, h, w = img.shape
    top = max(0, (h - size) // 2)
    left = max(0, (w - size) // 2)
    return img[:, top:top + size, left:left + size]


def pixel_displacement_to_velocity(dp_pixels: torch.Tensor, gsd: float, dt: float, theta_deg: float) -> torch.Tensor:
    """Equation (1) inverted: V = dp * g / (dt * cos(theta)), theta is off-nadir angle."""
    cos_t = float(torch.cos(torch.deg2rad(torch.tensor(theta_deg))).item())
    return dp_pixels * float(gsd) / (float(dt) * max(cos_t, 1e-6))


def velocity_to_pixel_displacement(v: torch.Tensor, gsd: float, dt: float, theta_deg: float) -> torch.Tensor:
    """Equation (1): dp = V * dt * cos(theta) / g."""
    cos_t = float(torch.cos(torch.deg2rad(torch.tensor(theta_deg))).item())
    return v * float(dt) * cos_t / float(gsd)