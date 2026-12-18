"""Evaluation metrics."""
from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _expand(mask: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = F.interpolate(mask, size=pred.shape[-2:], mode="nearest")
    return mask.to(pred.dtype)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mask = _expand(mask, pred)
    val = (pred - target).abs() * mask
    return float(val.sum().item() / (mask.sum().item() * pred.shape[1] + 1e-6))


def masked_rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mask = _expand(mask, pred)
    val = ((pred - target) ** 2) * mask
    return float(torch.sqrt(val.sum() / (mask.sum() * pred.shape[1] + 1e-6)).item())


@torch.no_grad()
def evaluate_dataset(model: torch.nn.Module, loader: Iterable, device: torch.device,
                     branch_scale: float = 1.0) -> dict:
    from .branches import run_branch
    model.eval()
    abs_sum = 0.0
    sq_sum = 0.0
    denom = 0.0
    n = 0
    for batch in loader:
        key = "image" if "image" in batch else "vis"
        image = batch[key].to(device)
        label = batch["label"].to(device)
        mask = _expand(batch["mask"].to(device), label)
        pred = run_branch(model, image, branch_scale)
        diff = pred - label
        abs_sum += float((diff.abs() * mask).sum().item())
        sq_sum += float(((diff ** 2) * mask).sum().item())
        denom += float(mask.sum().item() * pred.shape[1])
        n += image.shape[0]
    mae = abs_sum / (denom + 1e-6)
    rmse = float(torch.sqrt(torch.tensor(sq_sum / (denom + 1e-6))).item())
    return {"mae": mae, "rmse": rmse, "n": n}