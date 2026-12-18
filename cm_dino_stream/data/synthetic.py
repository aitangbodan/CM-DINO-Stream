"""Synthetic paired visible/infrared river-like data for smoke tests and pipeline verification.

The synthetic data are NOT a replacement for Hohai/Belgium/CDJJB. They are generated with
known velocity fields, water masks, and consecutive frames so every training/inference path
can be executed end-to-end without external datasets.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(path)


def _warp(img: torch.Tensor, disp_px: torch.Tensor) -> torch.Tensor:
    """Warp [3,H,W] frame so that frame1(x) = frame0(x - d(x)); disp_px=[dx,dy]."""
    _, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    dx = disp_px[0]
    dy = disp_px[1]
    gx = 2.0 * (xx - dx) / max(W - 1, 1) - 1.0
    gy = 2.0 * (yy - dy) / max(H - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    out = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0].clamp(0.0, 1.0)


def _texture(H: int, W: int, rng: np.random.Generator) -> torch.Tensor:
    """Multi-scale random scalar texture with bright particles."""
    out = torch.zeros(H, W)
    for k, scale in enumerate([2, 5, 11, 23]):
        n = rng.normal(size=(1, 1, max(2, H // scale), max(2, W // scale))).astype(np.float32)
        t = torch.from_numpy(n)
        t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        t = (t - t.mean()) / (t.std() + 1e-6)
        out += t / (2 ** k)
    out = (out - out.min()) / (out.max() - out.min() + 1e-6)
    # sparse bright particles
    particles = rng.random((H, W)).astype(np.float32)
    particles = torch.from_numpy((particles > 0.985).astype(np.float32))
    out = 0.72 * out + 0.28 * particles
    return out.clamp(0.0, 1.0)


def _render_visible(tex: torch.Tensor, rng: np.random.Generator, contrast: float = 0.42) -> torch.Tensor:
    H, W = tex.shape
    base = 0.52 + contrast * (tex - 0.5)
    # slight colour tint + sensor noise
    rgb = torch.stack([base * 0.92 + 0.03, base * 0.98, base * 0.90 + 0.05], dim=0)
    noise = torch.from_numpy(rng.normal(0, 0.012, size=rgb.shape).astype(np.float32))
    return (rgb + noise).clamp(0.0, 1.0)


def _render_infrared(tex: torch.Tensor, rng: np.random.Generator, contrast: float = 0.20) -> torch.Tensor:
    H, W = tex.shape
    t = F.avg_pool2d(tex[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    base = 0.48 + contrast * (t - 0.5)
    noise = torch.from_numpy(rng.normal(0, 0.035, size=(H, W)).astype(np.float32))
    z = (base + noise).clamp(0.0, 1.0)
    return z[None].repeat(3, 1, 1)


def make_velocity_field(H: int, W: int, u_s: float, exponent: float = 1.0 / 6.0,
                        rng: np.random.Generator | None = None, perturb: float = 0.06) -> torch.Tensor:
    """Smooth open-channel-like surface velocity field: transverse power-law profile + small perturbation."""
    x = torch.linspace(-0.98, 0.98, W)
    y = torch.linspace(0.0, 1.0, H)
    profile = torch.clamp(1.0 - x.abs(), min=0.0) ** exponent
    profile = profile / (profile.max() + 1e-6)
    phase = float(rng.uniform(0, 2 * math.pi)) if rng is not None else 0.0
    pert = 1.0 + perturb * torch.sin(2 * math.pi * y[:, None] + phase) * torch.cos(math.pi * x[None, :])
    u = u_s * profile[None, :] * pert
    v = 0.035 * u_s * profile[None, :] * torch.sin(math.pi * y[:, None] + phase)
    return torch.stack([u, v], dim=0).float()


def _write_sample(root: Path, split: str, idx: int, image: torch.Tensor, nxt: torch.Tensor,
                  velocity: torch.Tensor, H: int, W: int, meta: dict[str, Any],
                  image_name: str = "image", next_name: str = "next",
                  with_label: bool = True) -> dict[str, Any]:
    stem = f"{idx:04d}"
    img_rel = f"images/{split}/{stem}_{image_name}.png"
    nxt_rel = f"images/{split}/{stem}_{next_name}.png"
    _save_png(root / img_rel, image.permute(1, 2, 0).numpy())
    _save_png(root / nxt_rel, nxt.permute(1, 2, 0).numpy())
    row: dict[str, Any] = {image_name: img_rel, next_name: nxt_rel}
    row.update(meta)
    if with_label:
        h4, w4 = H // 4, W // 4
        vel_small = F.interpolate(velocity[None], size=(h4, w4), mode="bilinear", align_corners=False)[0]
        lab_rel = f"labels/{split}/{stem}.npy"
        (root / lab_rel).parent.mkdir(parents=True, exist_ok=True)
        np.save(root / lab_rel, vel_small.numpy().astype(np.float32))
        mask = np.ones((h4, w4), dtype=np.uint8) * 255
        mask_rel = f"masks/{split}/{stem}.png"
        (root / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        _save_png(root / mask_rel, (mask.astype(np.float32) / 255.0))
        row["target"] = lab_rel
        row["mask"] = mask_rel
    else:
        h4, w4 = H // 4, W // 4
        mask_rel = f"masks/{split}/{stem}_mask.png"
        _save_png(root / mask_rel, np.ones((h4, w4), dtype=np.float32))
        row["mask"] = mask_rel
    return row


def generate_dataset(out_dir: str | Path = "data/demo", image_size: int = 64, seed: int = 42,
                     n_source_train: int = 16, n_source_val: int = 4, n_source_test: int = 4,
                     n_target_unlabeled: int = 8, n_target_test: int = 4) -> dict[str, Any]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    H = W = int(image_size)
    base_meta = {"depth": 0.30, "gsd": 0.004, "theta_deg": 30.0, "fps": 25.0, "frame_step": 1.0}

    def sample_pair(split: str, idx: int, modality_mode: str, with_label: bool = True,
                    image_name: str = "image", next_name: str = "next") -> dict[str, Any]:
        u_s = float(rng.uniform(0.32, 0.62))
        vel = make_velocity_field(H, W, u_s, rng=rng)
        tex = _texture(H, W, rng)
        # pixel displacement from Equation (1), demo GSD chosen so displacement is in/near 2-8 px
        dt = base_meta["frame_step"] / base_meta["fps"]
        cos_t = math.cos(math.radians(base_meta["theta_deg"]))
        disp = vel * dt * cos_t / base_meta["gsd"]
        tex1 = _warp(tex[None].repeat(3, 1, 1), disp)[0]
        if modality_mode == "vis":
            img = _render_visible(tex, rng, contrast=float(rng.uniform(0.34, 0.48)))
            nxt = _render_visible(tex1, rng, contrast=float(rng.uniform(0.34, 0.48)))
        elif modality_mode == "ir":
            img = _render_infrared(tex, rng, contrast=float(rng.uniform(0.14, 0.26)))
            nxt = _render_infrared(tex1, rng, contrast=float(rng.uniform(0.14, 0.26)))
        elif modality_mode == "both":
            # paired source uses same physical flow; visible and infrared share texture/motion
            img = _render_visible(tex, rng, contrast=0.42)
            nxt = _render_visible(tex1, rng, contrast=0.42)
        else:
            raise ValueError(modality_mode)
        meta = dict(base_meta)
        meta.update({"u_s": round(u_s, 4), "modality": modality_mode})
        return _write_sample(root, split, idx, img, nxt, vel, H, W, meta, image_name, next_name, with_label)

    # paired source (visible and infrared views of the same physical flow)
    manifests: dict[str, list[dict[str, Any]]] = {"source_train": [], "source_val": [], "source_test": []}
    for split, n in [("source_train", n_source_train), ("source_val", n_source_val), ("source_test", n_source_test)]:
        for i in range(n):
            u_s = float(rng.uniform(0.32, 0.62))
            vel = make_velocity_field(H, W, u_s, rng=rng)
            tex = _texture(H, W, rng)
            dt = base_meta["frame_step"] / base_meta["fps"]
            disp = vel * dt * math.cos(math.radians(base_meta["theta_deg"])) / base_meta["gsd"]
            tex1 = _warp(tex[None].repeat(3, 1, 1), disp)[0]
            vis0 = _render_visible(tex, rng, 0.42)
            vis1 = _render_visible(tex1, rng, 0.42)
            ir0 = _render_infrared(tex, rng, 0.20)
            ir1 = _render_infrared(tex1, rng, 0.20)
            stem = f"{split}_{i:04d}"
            row = _write_sample(root, split, i, vis0, vis1, vel, H, W, dict(base_meta), "vis", "vis_next", True)
            # add IR files under same index using helper manually
            ir_rel = f"images/{split}/{i:04d}_ir.png"
            ir_next_rel = f"images/{split}/{i:04d}_ir_next.png"
            _save_png(root / ir_rel, ir0.permute(1, 2, 0).numpy())
            _save_png(root / ir_next_rel, ir1.permute(1, 2, 0).numpy())
            # _write_sample already saved target/mask for index i; copy paths to IR references
            row["ir"] = ir_rel
            row["ir_next"] = ir_next_rel
            row["vis"] = row.pop("vis")
            row["vis_next"] = row.pop("vis_next")
            row["u_s"] = round(u_s, 4)
            manifests[split].append(row)

    # unlabeled target frames (single modality per sample; daytime visible / nighttime infrared)
    target_rows = []
    for i in range(n_target_unlabeled):
        mode = "vis" if i % 2 == 0 else "ir"
        target_rows.append(sample_pair("target_unlabeled", i, mode, with_label=False, image_name="image", next_name="next"))
    # labeled target test clips
    test_rows = []
    for i in range(n_target_test):
        mode = "vis" if i % 2 == 0 else "ir"
        test_rows.append(sample_pair("target_test", i, mode, with_label=True, image_name="image", next_name="next"))

    for name, rows in manifests.items():
        with open(root / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, rows in [("target_unlabeled", target_rows), ("target_test", test_rows)]:
        with open(root / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {k: len(v) for k, v in manifests.items()}
    stats.update({"target_unlabeled": len(target_rows), "target_test": len(test_rows),
                  "image_size": H, "seed": seed})
    with open(root / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


if __name__ == "__main__":
    print(generate_dataset())