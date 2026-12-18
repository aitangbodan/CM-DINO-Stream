"""CM-DINO-Stream model: frozen ViT backbone + trainable CNN motion encoder + cross-attention fusion."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import build_backbone


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, c)


class ConvMotionEncoder(nn.Module):
    """CNN motion encoder returning features at 1/4, 1/8 and 1/16 resolution."""
    def __init__(self, base: int = 16):
        super().__init__()
        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1), _gn(cout), nn.GELU(),
                                 nn.Conv2d(cout, cout, 3, stride=1, padding=1), _gn(cout), nn.GELU())
        self.stem = nn.Sequential(nn.Conv2d(3, base, 3, stride=2, padding=1), _gn(base), nn.GELU())
        self.s2 = block(base, base * 2)   # 1/4
        self.s3 = block(base * 2, base * 4)  # 1/8
        self.s4 = block(base * 4, base * 4)  # 1/16
        self.out_channels = {"c4": base * 2, "c8": base * 4, "c16": base * 4}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f2 = self.stem(x)
        f4 = self.s2(f2)
        f8 = self.s3(f4)
        f16 = self.s4(f8)
        return {"c4": f4, "c8": f8, "c16": f16}


class CrossAttentionFusion(nn.Module):
    """Cross-attention from CNN feature tokens (queries) to frozen ViT patch tokens (keys/values)."""
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        out = self.attn(q, kv, kv, need_weights=False)[0]
        q_tokens = q_tokens + out
        q_tokens = q_tokens + self.ffn(self.norm2(q_tokens))
        return q_tokens


class CMDINOStream(nn.Module):
    """Output-space cross-modal consistency network for river surface velocimetry.

    Input:  [B,3,H,W] normalized image tile.
    Output: [B,2,H/4,W/4] velocity field (x/y components, physical units).
    """
    def __init__(self, backbone: nn.Module, backbone_dim: int, cnn_base: int = 16,
                 fuse_dim: int = 64, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.encoder = ConvMotionEncoder(base=cnn_base)
        self.fuse_dim = int(fuse_dim)
        self.vit_proj = nn.Linear(backbone_dim, fuse_dim)
        self.proj_c4 = nn.Conv2d(self.encoder.out_channels["c4"], fuse_dim, 1)
        self.proj_c8 = nn.Conv2d(self.encoder.out_channels["c8"], fuse_dim, 1)
        self.proj_c16 = nn.Conv2d(self.encoder.out_channels["c16"], fuse_dim, 1)
        self.fuse8 = CrossAttentionFusion(fuse_dim, heads, dropout)
        self.fuse16 = CrossAttentionFusion(fuse_dim, heads, dropout)
        self.decoder = nn.Sequential(
            nn.Conv2d(fuse_dim, fuse_dim, 3, padding=1), _gn(fuse_dim), nn.GELU(),
            nn.Conv2d(fuse_dim, fuse_dim, 3, padding=1), _gn(fuse_dim), nn.GELU(),
        )
        self.head = nn.Conv2d(fuse_dim, 2, kernel_size=3, padding=1)
        self.head_final_act = nn.Identity()

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, _, H, W = x.shape
        target_hw = (H // 4, W // 4)
        with torch.no_grad():
            tokens, grid = self.backbone(x)
        kv = self.vit_proj(tokens)  # [B,N,D]
        feats = self.encoder(x)
        c4 = self.proj_c4(feats["c4"])
        c8 = self.proj_c8(feats["c8"])
        c16 = self.proj_c16(feats["c16"])
        # cross-attention at 1/8 and 1/16 scales (keeps attention memory manageable on 320px tiles)
        q8 = c8.flatten(2).transpose(1, 2)
        f8 = self.fuse8(q8, kv).transpose(1, 2).reshape(c8.shape)
        q16 = c16.flatten(2).transpose(1, 2)
        f16 = self.fuse16(q16, kv).transpose(1, 2).reshape(c16.shape)
        d = F.interpolate(f16, size=f8.shape[-2:], mode="bilinear", align_corners=False) + f8
        d = F.interpolate(d, size=c4.shape[-2:], mode="bilinear", align_corners=False) + c4
        d = self.decoder(d)
        if tuple(d.shape[-2:]) != target_hw:
            d = F.interpolate(d, size=target_hw, mode="bilinear", align_corners=False)
        return d, grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, _ = self.encode(x)
        return self.head_final_act(self.head(d))


def build_model(cfg: dict) -> CMDINOStream:
    mcfg = cfg.get("model", {})
    backbone, dim = build_backbone(mcfg.get("backbone", {}))
    model = CMDINOStream(
        backbone=backbone,
        backbone_dim=dim,
        cnn_base=int(mcfg.get("cnn_base", 16)),
        fuse_dim=int(mcfg.get("fuse_dim", 64)),
        heads=int(mcfg.get("fusion_heads", 4)),
        dropout=float(mcfg.get("dropout", 0.0)),
    )
    return model


def load_model_from_checkpoint(path: str, cfg: dict, map_location: str = "cpu") -> CMDINOStream:
    model = build_model(cfg)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model