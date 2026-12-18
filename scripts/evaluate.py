"""Evaluate CM-DINO-Stream on a labeled target test manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.config import load_config
from cm_dino_stream.data import TargetLabeledDataset, make_loader
from cm_dino_stream.metrics import evaluate_dataset, masked_mae, masked_rmse
from cm_dino_stream.model import load_model_from_checkpoint
from cm_dino_stream.branches import run_branch
from cm_dino_stream.scheduler import MeasurementAwareInference
from cm_dino_stream.utils import get_device, save_json


@torch.no_grad()
def evaluate_auto(model, loader, device, cfg):
    infer = MeasurementAwareInference(model, cfg)
    maes, rmses, branches = [], [], []
    for batch in loader:
        image = batch["image"].to(device); nxt = batch["next"].to(device)
        label = batch["label"].to(device); mask = batch["mask"].to(device)
        for i in range(image.shape[0]):
            vel, info = infer.infer_tile(image[i:i + 1], nxt[i:i + 1])
            maes.append(masked_mae(vel, label[i:i + 1], mask[i:i + 1]))
            rmses.append(masked_rmse(vel, label[i:i + 1], mask[i:i + 1]))
            branches.append(info["branch"])
    return {"mae": sum(maes) / max(len(maes), 1), "rmse": sum(rmses) / max(len(rmses), 1),
            "n": len(maes), "branches": branches}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--branch", default="M", choices=["M", "S", "H", "auto"])
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_device = get_device(cfg.get("device", "auto"))
    manifest = args.manifest or cfg["data"]["target_test_manifest"]
    ds = TargetLabeledDataset(manifest, tile_size=int(cfg["data"].get("tile_size", 320)))
    loader = make_loader(ds, int(cfg["train"].get("batch_size", 2)), False, 0)
    model = load_model_from_checkpoint(args.checkpoint, cfg, map_location=str(set_device)).to(set_device)
    if args.branch == "auto":
        result = evaluate_auto(model, loader, set_device, cfg)
    else:
        scale = float(cfg.get("model", {}).get("branches", {"S": 2.0, "M": 1.0, "H": 0.5})[args.branch])
        result = evaluate_dataset(model, loader, set_device, branch_scale=scale)
        result["branch"] = args.branch
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        save_json(args.output, result)


if __name__ == "__main__":
    main()