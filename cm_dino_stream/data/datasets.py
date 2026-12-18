"""Datasets and manifest loading for paired source data and unlabeled / labeled target data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, DataLoader

from .preprocessing import load_image, load_label, load_mask, center_crop_or_pad


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def _abs(root: Path, p: str | None) -> str | None:
    if p is None:
        return None
    q = Path(p)
    return str(q if q.is_absolute() else (root / q))


def _meta(row: dict[str, Any]) -> dict[str, float]:
    return {
        "depth": float(row.get("depth", 0.3)),
        "gsd": float(row.get("gsd", 0.004)),
        "theta_deg": float(row.get("theta_deg", 0.0)),
        "fps": float(row.get("fps", 25.0)),
        "frame_step": float(row.get("frame_step", 1.0)),
    }


class PairedSourceDataset(Dataset):
    """Labeled indoor paired visible/infrared samples (Hohai-style manifest)."""
    def __init__(self, manifest: str | Path, tile_size: int = 320, root: str | Path | None = None):
        self.path = Path(manifest)
        self.root = Path(root) if root is not None else self.path.parent
        self.tile_size = int(tile_size)
        self.rows = read_manifest(self.path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        T = self.tile_size
        vis = center_crop_or_pad(load_image(_abs(self.root, r["vis"])), T)
        ir = center_crop_or_pad(load_image(_abs(self.root, r["ir"])), T)
        vis_next = center_crop_or_pad(load_image(_abs(self.root, r.get("vis_next", r["vis"]))), T)
        ir_next = center_crop_or_pad(load_image(_abs(self.root, r.get("ir_next", r["ir"]))), T)
        label = load_label(_abs(self.root, r["target"]))
        mask = load_mask(_abs(self.root, r["mask"]), size=(T // 4, T // 4))
        return {"vis": vis, "ir": ir, "vis_next": vis_next, "ir_next": ir_next,
                "label": label, "mask": mask, "meta": _meta(r)}


class TargetUnlabeledDataset(Dataset):
    """Unlabeled field frames (CDJJB-style manifest) for confidence-weighted self-training."""
    def __init__(self, manifest: str | Path, tile_size: int = 320, root: str | Path | None = None):
        self.path = Path(manifest)
        self.root = Path(root) if root is not None else self.path.parent
        self.tile_size = int(tile_size)
        self.rows = read_manifest(self.path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        T = self.tile_size
        image = center_crop_or_pad(load_image(_abs(self.root, r["image"])), T)
        nxt = center_crop_or_pad(load_image(_abs(self.root, r.get("next", r["image"]))), T)
        if r.get("mask"):
            mask = load_mask(_abs(self.root, r["mask"]), size=(T // 4, T // 4))
        else:
            mask = torch.ones(1, T // 4, T // 4)
        return {"image": image, "next": nxt, "mask": mask, "meta": _meta(r),
                "modality": r.get("modality", "unknown")}


class TargetLabeledDataset(Dataset):
    """Labeled target test set using the constructed reference field."""
    def __init__(self, manifest: str | Path, tile_size: int = 320, root: str | Path | None = None):
        self.path = Path(manifest)
        self.root = Path(root) if root is not None else self.path.parent
        self.tile_size = int(tile_size)
        self.rows = read_manifest(self.path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        T = self.tile_size
        image = center_crop_or_pad(load_image(_abs(self.root, r["image"])), T)
        nxt = center_crop_or_pad(load_image(_abs(self.root, r.get("next", r["image"]))), T)
        label = load_label(_abs(self.root, r["target"]))
        if r.get("mask"):
            mask = load_mask(_abs(self.root, r["mask"]), size=(T // 4, T // 4))
        else:
            mask = torch.ones(1, T // 4, T // 4)
        return {"image": image, "next": nxt, "label": label, "mask": mask,
                "meta": _meta(r), "modality": r.get("modality", "unknown")}


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate_fn,
                      pin_memory=False, drop_last=False)