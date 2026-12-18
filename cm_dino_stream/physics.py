"""Physics-guided priors, confidence weights and spatial screening."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def _gray(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def texture_confidence(x: torch.Tensor, window: int = 7) -> torch.Tensor:
    """c_tex: local gradient/texture energy normalized per sample to [0,1], shape [B,1,H,W]."""
    g = _gray(x)
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), ky)
    energy = torch.sqrt(gx * gx + gy * gy + 1e-6)
    energy = F.avg_pool2d(energy, kernel_size=window, stride=1, padding=window // 2)
    c = energy / (energy.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return c.clamp(0.0, 1.0)


def _sobel_grad(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    gx = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), ky)
    return gx, gy


def horn_schunck_flow(img0: torch.Tensor, img1: torch.Tensor, iterations: int = 12, alpha: float = 0.1) -> torch.Tensor:
    """Classical Horn-Schunck dense optical flow on normalized RGB images.

    Returns pixel displacement [B,2,H,W] (channel 0 = x, channel 1 = y) for frame0 -> frame1.
    """
    i0 = _gray(img0)
    i1 = _gray(img1)
    gx0, gy0 = _sobel_grad(i0)
    gx1, gy1 = _sobel_grad(i1)
    fx = 0.5 * (gx0 + gx1)
    fy = 0.5 * (gy0 + gy1)
    ft = i1 - i0
    B, _, H, W = i0.shape
    u = torch.zeros(B, 1, H, W, device=img0.device, dtype=img0.dtype)
    v = torch.zeros(B, 1, H, W, device=img0.device, dtype=img0.dtype)
    k = torch.tensor([[1 / 12, 1 / 6, 1 / 12], [1 / 6, 0, 1 / 6], [1 / 12, 1 / 6, 1 / 12]],
                     device=img0.device, dtype=img0.dtype).view(1, 1, 3, 3)
    denom = alpha * alpha + fx * fx + fy * fy + 1e-6
    for _ in range(int(iterations)):
        u_avg = F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), k)
        v_avg = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), k)
        dp = (fx * u_avg + fy * v_avg + ft) / denom
        u = u_avg - fx * dp
        v = v_avg - fy * dp
    return torch.cat([u, v], dim=1)


def _sample_flow(flow: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """Sample flow at coordinates x + disp_x, y + disp_y; inputs [B,2,H,W] in pixel units."""
    B, _, H, W = flow.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=flow.device, dtype=flow.dtype),
                            torch.arange(W, device=flow.device, dtype=flow.dtype), indexing="ij")
    gx = 2.0 * (xx[None] + disp[:, 0]) / max(W - 1, 1) - 1.0
    gy = 2.0 * (yy[None] + disp[:, 1]) / max(H - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # [B,H,W,2]
    return F.grid_sample(flow, grid, mode="bilinear", padding_mode="border", align_corners=True)


def forward_backward_confidence(img0: torch.Tensor, img1: torch.Tensor, iterations: int = 12,
                                threshold: float = 1.0, alpha: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """c_fb: 1 where forward-backward consistency error <= threshold (1 px), shape [B,1,H,W]."""
    f01 = horn_schunck_flow(img0, img1, iterations=iterations, alpha=alpha)
    f10 = horn_schunck_flow(img1, img0, iterations=iterations, alpha=alpha)
    f10_warped = _sample_flow(f10, f01)
    err = (f01 + f10_warped).norm(dim=1, keepdim=True)
    c_fb = (err <= float(threshold)).to(img0.dtype)
    return c_fb, err


def power_law_profile_term(v_pseudo: torch.Tensor, mask: torch.Tensor, exponent: float = 1.0 / 6.0,
                           tau: float = 0.25) -> torch.Tensor:
    """c_pl: attenuation weight from deviation to the transverse analogue of the power-law profile prior.

    v_pseudo: [B,2,h,w]; mask: [B,1,h,w].  Returns [B,1,h,w] in (0,1].
    """
    B, _, h, w = v_pseudo.shape
    speed = torch.sqrt(v_pseudo[:, 0:1] ** 2 + v_pseudo[:, 1:2] ** 2 + 1e-6)
    x = torch.linspace(-0.98, 0.98, w, device=v_pseudo.device, dtype=v_pseudo.dtype)
    prof = torch.clamp(1.0 - x.abs(), min=0.0) ** float(exponent)
    prof = prof / (prof.max() + 1e-6)
    prof = prof.view(1, 1, 1, w).expand(B, 1, h, w)
    m = mask.to(v_pseudo.dtype)
    amp = (speed * prof * m).sum(dim=(1, 2, 3), keepdim=True) / ((prof * prof * m).sum(dim=(1, 2, 3), keepdim=True) + 1e-6)
    ref = amp * prof
    rel = (speed - ref).abs() / (speed + 0.05 + 1e-6)
    c_pl = torch.exp(-rel / max(float(tau), 1e-6))
    return c_pl.clamp(1e-4, 1.0)


def screening_mask(fb_conf: torch.Tensor, velocity: torch.Tensor, depth: float = 0.30,
                   fr_threshold: float = 0.5, cv_threshold: float = 0.3,
                   gravity: float = 9.81) -> torch.Tensor:
    """Three-item screening: Fr <= 0.5, CV_lat <= 0.3, FB <= 1 px. Returns float mask [B,1,h,w]."""
    speed = torch.sqrt(velocity[:, 0:1] ** 2 + velocity[:, 1:2] ** 2 + 1e-6)
    fr = speed / math.sqrt(gravity * max(float(depth), 1e-3))
    # spatial coefficient of variation of the transverse velocity gradient
    u = velocity[:, 0:1]
    grad = torch.zeros_like(u)
    if u.shape[-1] > 1:
        grad[:, :, :, :-1] = (u[:, :, :, 1:] - u[:, :, :, :-1]).abs()
    mean = grad.mean(dim=(2, 3), keepdim=True) + 1e-6
    std = grad.std(dim=(2, 3), keepdim=True, unbiased=False)
    cv = std / mean
    if fb_conf.shape[-2:] != velocity.shape[-2:]:
        fb_conf = F.interpolate(fb_conf, size=velocity.shape[-2:], mode="nearest")
    mask = (fr <= float(fr_threshold)) & (cv <= float(cv_threshold)) & (fb_conf > 0.5)
    return mask.to(velocity.dtype)