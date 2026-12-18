"""Loss functions implementing Equations (5)-(9) of CM-DINO-Stream."""
from __future__ import annotations

import torch
import torch.nn.functional as F

_EPS = 1e-6


def _expand_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if mask.shape[-2:] != target.shape[-2:]:
        mask = F.interpolate(mask, size=target.shape[-2:], mode="nearest")
    return mask.to(target.dtype)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = _expand_mask(mask, pred)
    diff = (pred - target).abs() * mask
    denom = mask.sum() * pred.shape[1] + _EPS
    return diff.sum() / denom


def masked_l2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = _expand_mask(mask, pred)
    diff = (pred - target) ** 2 * mask
    denom = mask.sum() * pred.shape[1] + _EPS
    return diff.sum() / denom


def source_supervised_loss(v_vis: torch.Tensor, v_ir: torch.Tensor,
                           target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L_sup: average supervised regression loss over visible and infrared source streams."""
    return 0.5 * (masked_l1(v_vis, target, mask) + masked_l1(v_ir, target, mask))


def consistency_loss(v_vis: torch.Tensor, v_ir: torch.Tensor, mask: torch.Tensor,
                    norm: str = "l1") -> torch.Tensor:
    """Equation (5): symmetric bidirectional output-space cross-modal consistency loss."""
    if norm.lower() == "l1":
        a = masked_l1(v_vis, v_ir, mask)
        b = masked_l1(v_ir, v_vis, mask)
    elif norm.lower() in ("l2", "mse"):
        a = masked_l2(v_vis, v_ir, mask)
        b = masked_l2(v_ir, v_vis, mask)
    else:
        raise ValueError(f"Unknown consistency norm: {norm}")
    return 0.5 * (a + b)


def mutual_supervision_loss(v_teacher: torch.Tensor, v_student: torch.Tensor,
                            teacher_weight: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Equation (6): teacher-weighted mutual supervision loss with gradient stopping on teacher."""
    mask = _expand_mask(mask, v_teacher).to(v_teacher.dtype)
    if teacher_weight.shape[-2:] != v_teacher.shape[-2:]:
        teacher_weight = F.interpolate(teacher_weight, size=v_teacher.shape[-2:], mode="bilinear", align_corners=False)
    w = teacher_weight.to(v_teacher.dtype).clamp(0.0, 1.0) * mask
    diff = (v_student - v_teacher.detach()).abs()
    return (w * diff).sum() / (w.sum() * v_teacher.shape[1] + _EPS)


def weighted_self_training_loss(v_pred: torch.Tensor, v_pseudo: torch.Tensor,
                                pixel_weight: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Equation (9): confidence-weighted self-training loss; pseudo-label values are unchanged."""
    mask = _expand_mask(mask, v_pred).to(v_pred.dtype)
    if pixel_weight.shape[-2:] != v_pred.shape[-2:]:
        pixel_weight = F.interpolate(pixel_weight, size=v_pred.shape[-2:], mode="bilinear", align_corners=False)
    w = pixel_weight.to(v_pred.dtype).clamp(0.0, 1.0) * mask
    diff = (v_pred - v_pseudo.detach()).abs()
    denom = mask.sum() * v_pred.shape[1] + _EPS
    return (w * diff).sum() / denom