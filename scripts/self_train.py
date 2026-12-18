"""Stage 2: confidence-weighted field self-training with decoupled physical priors."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.config import load_config
from cm_dino_stream.data import TargetUnlabeledDataset, make_loader
from cm_dino_stream.losses import weighted_self_training_loss
from cm_dino_stream.model import build_model
from cm_dino_stream.physics import texture_confidence, forward_backward_confidence, power_law_profile_term, screening_mask
from cm_dino_stream.utils import set_seed, get_device, save_checkpoint, save_json


def _resize_map(x: torch.Tensor, size) -> torch.Tensor:
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="source pretraining checkpoint (defaults to config source_ckpt)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))
    tcfg = cfg["train"]; dcfg = cfg["data"]; lcfg = cfg.get("losses", {})
    ckpt_path = args.checkpoint or tcfg.get("source_ckpt")
    if not ckpt_path or not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Source checkpoint not found: {ckpt_path}. Run scripts/train_source.py first.")

    model = build_model(cfg).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state), strict=True)
    model.backbone.eval()
    for p in model.backbone.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))

    tile = int(dcfg.get("tile_size", 320))
    ds = TargetUnlabeledDataset(dcfg["target_train_manifest"], tile_size=tile)
    loader = make_loader(ds, int(tcfg.get("self_batch_size", tcfg.get("batch_size", 2))), True, int(dcfg.get("num_workers", 0)))
    fb_iters = int(lcfg.get("fb_iterations", 10))
    screening_on = bool(cfg.get("screening", {}).get("enabled", True))
    epochs = int(tcfg.get("self_epochs", 1))
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []
    print(f"[self-train] device={device} samples={len(ds)} epochs={epochs}")

    for epoch in range(1, epochs + 1):
        teacher = copy.deepcopy(model)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        model.train(); model.backbone.eval()
        sums = {"loss": 0.0, "weight_sum": 0.0}
        steps = 0
        for batch in loader:
            image = batch["image"].to(device); nxt = batch["next"].to(device)
            mask = batch["mask"].to(device)
            metas = batch["meta"]
            depth = sum(float(m["depth"]) for m in metas) / max(len(metas), 1)
            with torch.no_grad():
                v_pseudo = teacher(image)
            v = model(image)
            c_tex = texture_confidence(image)
            c_fb, _ = forward_backward_confidence(image, nxt, iterations=fb_iters)
            size = v.shape[-2:]
            c_tex = _resize_map(c_tex, size)
            c_fb = _resize_map(c_fb, size)
            c_pl = power_law_profile_term(v_pseudo, mask)
            w = c_tex * c_fb * c_pl
            if screening_on:
                sm = screening_mask(c_fb, v_pseudo, depth=depth)
                w = w * sm
                # keep a valid fallback only if all candidate pixels are screened out (report in weight_sum)
            loss = weighted_self_training_loss(v, v_pseudo, w, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if float(tcfg.get("grad_clip", 1.0)) > 0:
                torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("grad_clip", 1.0)))
            opt.step()
            sums["loss"] += float(loss.item())
            sums["weight_sum"] += float((w * mask).sum().item())
            steps += 1
        row = {"epoch": epoch, "loss": sums["loss"] / max(steps, 1), "weight_sum": sums["weight_sum"] / max(steps, 1)}
        lr_sched.step()
        history.append(row)
        print(f"[self-train] epoch {epoch}/{epochs} loss={row['loss']:.6f} weight_sum={row['weight_sum']:.2f}")

    out_dir = Path(tcfg.get("output_dir", "outputs/smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = tcfg.get("target_ckpt", str(out_dir / "target.pt"))
    save_checkpoint(ckpt, model, cfg, extra={"stage": "target_self_training", "history": history})
    save_json(out_dir / "self_train_metrics.json", {"history": history})
    print(f"[self-train] saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()