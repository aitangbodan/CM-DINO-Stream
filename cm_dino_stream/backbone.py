"""Vision backbones.

The default `tiny_vit` is a lightweight, dependency-free ViT with patch size 14 and the same
patch-token layout as DINOv3 ViT-B/14 (320x320 -> 22x22 = 484 tokens). It is intended for
CPU smoke tests and pipeline verification. For real experiments set backbone.type to
`dinov3_vitb14` and install timm (or provide a compatible local implementation).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class _TinyBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViTBackbone(nn.Module):
    """Minimal ViT backbone with DINOv3-compatible patch geometry (patch=14 by default)."""
    def __init__(self, patch_size: int = 14, embed_dim: int = 32, depth: int = 2,
                 num_heads: int = 2, max_grid: int = 48, dropout: float = 0.0):
        super().__init__()
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.max_grid = int(max_grid)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_grid, max_grid, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([_TinyBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, _, H, W = x.shape
        f = self.patch_embed(x)
        gh, gw = f.shape[-2], f.shape[-1]
        if gh > self.max_grid or gw > self.max_grid:
            raise ValueError(f"Patch grid {gh}x{gw} exceeds max_grid={self.max_grid}")
        tok = f.flatten(2).transpose(1, 2)  # [B,N,D]
        pos = self.pos_embed[:, :gh, :gw, :].reshape(1, gh * gw, self.embed_dim)
        tok = tok + pos
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        return tok, (gh, gw)


class DINOv3Backbone(nn.Module):
    """Optional DINOv3 ViT-B/14 wrapper through timm.

    Requires `pip install timm` and (if pretrained=True) internet/offline weights.
    The wrapper is deliberately defensive about output layouts: [B,N,D], [B,D,h,w], or tuple.
    """
    def __init__(self, model_name: str = "vit_base_patch14_dinov3", pretrained: bool = True,
                 image_size: int = 320, patch_size: int = 14, **_):
        super().__init__()
        try:
            import timm
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "backbone.type=dinov3_vitb14 requires timm. Install timm or use backbone.type=tiny_vit for a CPU smoke test."
            ) from exc
        self.patch_size = int(patch_size)
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=image_size, drop_rate=0.0)
        self.embed_dim = int(getattr(self.model, "embed_dim", 768))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, _, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size
        h = self.model.forward_features(x)
        if isinstance(h, (tuple, list)):
            h = h[0]
        if h.ndim == 4:  # [B,D,h,w]
            tokens = h.flatten(2).transpose(1, 2)
        elif h.ndim == 3:  # [B,N,D]
            n = gh * gw
            tokens = h if h.shape[1] == n else h[:, -n:, :]
        else:
            raise ValueError(f"Unexpected DINOv3 feature shape: {tuple(h.shape)}")
        return tokens, (gh, gw)


def build_backbone(cfg: dict) -> tuple[nn.Module, int]:
    btype = str(cfg.get("type", "tiny_vit")).lower()
    if btype in ("tiny_vit", "tinyvit", "vit_tiny"):
        backbone = TinyViTBackbone(
            patch_size=int(cfg.get("patch_size", 14)),
            embed_dim=int(cfg.get("embed_dim", 32)),
            depth=int(cfg.get("depth", 2)),
            num_heads=int(cfg.get("num_heads", 2)),
            max_grid=int(cfg.get("max_grid", 48)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    elif btype in ("dinov3_vitb14", "dinov3", "dino_v3"):
        backbone = DINOv3Backbone(
            model_name=cfg.get("model_name", "vit_base_patch14_dinov3"),
            pretrained=bool(cfg.get("pretrained", True)),
            image_size=int(cfg.get("image_size", 320)),
            patch_size=int(cfg.get("patch_size", 14)),
        )
    else:
        raise ValueError(f"Unknown backbone type: {btype}")
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    return backbone, int(backbone.embed_dim)