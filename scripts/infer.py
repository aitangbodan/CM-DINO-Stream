"""Inference for one image tile/frame using measurement-aware branch routing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.config import load_config
from cm_dino_stream.data.preprocessing import load_image, center_crop_or_pad
from cm_dino_stream.model import load_model_from_checkpoint
from cm_dino_stream.scheduler import MeasurementAwareInference
from cm_dino_stream.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--next", default=None, help="optional next-frame image for displacement estimation")
    ap.add_argument("--out", default="outputs/inference_velocity.npy")
    ap.add_argument("--preview", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "auto"))
    tile = int(cfg["data"].get("tile_size", 320))
    model = load_model_from_checkpoint(args.checkpoint, cfg, map_location=str(device)).to(device)
    image = center_crop_or_pad(load_image(args.image), tile).unsqueeze(0).to(device)
    nxt = None
    if args.next:
        nxt = center_crop_or_pad(load_image(args.next), tile).unsqueeze(0).to(device)
    infer = MeasurementAwareInference(model, cfg)
    vel, info = infer.infer_tile(image, nxt)
    arr = vel[0].detach().cpu().numpy()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr.astype(np.float32))
    print(f"saved velocity field {arr.shape} -> {out}")
    print(f"branch={info['branch']} dp_ref={info['dp_ref']:.3f}px avg_latency={info['avg_latency_ms']:.2f}ms")
    if args.preview:
        mag = np.sqrt((arr ** 2).sum(axis=0))
        mag = mag / (mag.max() + 1e-6)
        img = (np.clip(mag, 0, 1) * 255).astype(np.uint8)
        p = Path(args.preview); p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).resize((arr.shape[2] * 8, arr.shape[1] * 8), Image.Resampling.NEAREST).save(p)
        print(f"saved preview -> {p}")


if __name__ == "__main__":
    main()