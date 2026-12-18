"""Branches, scale-consistent inference and tiled inference."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _scaled_size(H: int, W: int, scale_factor: float) -> Tuple[int, int]:
    """scale_factor s: s>1 means downsampling by s (Branch-S), s<1 means upsampling."""
    s = float(scale_factor)
    if s <= 0:
        raise ValueError("scale_factor must be positive")
    return max(4, int(round(H / s))), max(4, int(round(W / s)))


def run_branch(model: torch.nn.Module, x: torch.Tensor, scale_factor: float = 1.0) -> torch.Tensor:
    """Run one branch at rescaled input and return velocity at the reference output grid H/4 x W/4."""
    _, _, H, W = x.shape
    out_hw = (max(1, H // 4), max(1, W // 4))
    if abs(float(scale_factor) - 1.0) < 1e-8:
        out = model(x)
    else:
        sh, sw = _scaled_size(H, W, scale_factor)
        xs = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)
        out = model(xs)
    if tuple(out.shape[-2:]) != out_hw:
        out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=False)
    return out


def tiled_inference(model: torch.nn.Module, x: torch.Tensor, tile_size: int = 320, overlap: int = 16,
                    scale_factor: float = 1.0) -> torch.Tensor:
    """Overlapping 320x320 tiled inference (the paper uses 16 px overlap between adjacent tiles)."""
    if x.ndim == 3:
        x = x.unsqueeze(0)
    B, _, H, W = x.shape
    tile = int(tile_size)
    if H <= tile and W <= tile:
        return run_branch(model, x, scale_factor)
    stride = max(1, tile - int(overlap))
    out_h, out_w = max(1, H // 4), max(1, W // 4)
    canvas = torch.zeros(B, 2, out_h, out_w, device=x.device, dtype=x.dtype)
    counts = torch.zeros(B, 1, out_h, out_w, device=x.device, dtype=x.dtype)
    ys = list(range(0, max(1, H - tile + 1), stride))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if ys[-1] != max(0, H - tile):
        ys.append(max(0, H - tile))
    if xs[-1] != max(0, W - tile):
        xs.append(max(0, W - tile))
    for y in ys:
        for x0 in xs:
            y2, x2 = min(H, y + tile), min(W, x0 + tile)
            y1, x1 = max(0, y2 - tile), max(0, x2 - tile)
            patch = x[:, :, y1:y2, x1:x2]
            if patch.shape[-2] < tile or patch.shape[-1] < tile:
                patch = F.pad(patch, (0, tile - patch.shape[-1], 0, tile - patch.shape[-2]), mode="replicate")
            pred = run_branch(model, patch, scale_factor)
            ph, pw = pred.shape[-2:]
            oy1, ox1 = y1 // 4, x1 // 4
            oy2, ox2 = min(out_h, oy1 + ph), min(out_w, ox1 + pw)
            hh, ww = oy2 - oy1, ox2 - ox1
            if hh <= 0 or ww <= 0:
                continue
            canvas[:, :, oy1:oy2, ox1:ox2] += pred[:, :, :hh, :ww]
            counts[:, :, oy1:oy2, ox1:ox2] += 1.0
    return canvas / counts.clamp_min(1.0)