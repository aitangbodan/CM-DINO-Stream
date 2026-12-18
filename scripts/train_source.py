"""Stage 1: source-domain pretraining of CM-DINO-Stream on paired visible/infrared data."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.config import load_config
from cm_dino_stream.data import PairedSourceDataset, make_loader
from cm_dino_stream.losses import source_supervised_loss, consistency_loss, mutual_supervision_loss
from cm_dino_stream.metrics import evaluate_dataset
from cm_dino_stream.model import build_model
from cm_dino_stream.physics import texture_confidence, forward_backward_confidence
from cm_dino_stream.utils import set_seed, get_device, save_checkpoint, save_json, count_parameters


def _resize_map(x: torch.Tensor, size) -> torch.Tensor:
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))

    dcfg = cfg["data"]
    tcfg = cfg["train"]
    lcfg = cfg.get("losses", {})
    tile = int(dcfg.get("tile_size", 320))
    train_ds = PairedSourceDataset(dcfg["source_train_manifest"], tile_size=tile)
    val_ds = PairedSourceDataset(dcfg["source_val_manifest"], tile_size=tile)
    train_loader = make_loader(train_ds, int(tcfg.get("batch_size", 2)), True, int(dcfg.get("num_workers", 0)))
    val_loader = make_loader(val_ds, int(tcfg.get("batch_size", 2)), False, 0)

    model = build_model(cfg).to(device)
    model.backbone.eval()
    for p in model.backbone.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))

    lam_c = float(lcfg.get("lambda_c", 0.3))
    lam_m = float(lcfg.get("lambda_m", 0.5))
    norm = str(lcfg.get("consistency_norm", "l1"))
    fb_iters = int(lcfg.get("fb_iterations", 10))
    epochs = int(tcfg.get("source_epochs", 2))
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []
    print(f"[source] device={device} train={len(train_ds)} val={len(val_ds)} params={count_parameters(model)}")

    for epoch in range(1, epochs + 1):
        model.train()
        model.backbone.eval()
        sums = {"loss": 0.0, "sup": 0.0, "cons": 0.0, "stu": 0.0}
        steps = 0
        for batch in train_loader:
            vis = batch["vis"].to(device); ir = batch["ir"].to(device)
            vis_n = batch["vis_next"].to(device); ir_n = batch["ir_next"].to(device)
            label = batch["label"].to(device); mask = batch["mask"].to(device)
            v_vis = model(vis); v_ir = model(ir)
            l_sup = source_supervised_loss(v_vis, v_ir, label, mask)
            l_cons = consistency_loss(v_vis, v_ir, mask, norm=norm)

            c_tex_vis = texture_confidence(vis); c_tex_ir = texture_confidence(ir)
            c_fb_vis, _ = forward_backward_confidence(vis, vis_n, iterations=fb_iters)
            c_fb_ir, _ = forward_backward_confidence(ir, ir_n, iterations=fb_iters)
            size = v_vis.shape[-2:]
            w_vis = _resize_map(c_tex_vis, size) * _resize_map(c_fb_vis, size)
            w_ir = _resize_map(c_tex_ir, size) * _resize_map(c_fb_ir, size)
            # teacher modality selected by mean texture confidence inside the water mask
            m = F.interpolate(mask, size=size, mode="nearest")
            mask_sum = m.sum(dim=(1, 2, 3)) + 1e-6
            tex_vis_mean = (_resize_map(c_tex_vis, size) * m).sum(dim=(1, 2, 3)) / mask_sum
            tex_ir_mean = (_resize_map(c_tex_ir, size) * m).sum(dim=(1, 2, 3)) / mask_sum
            teacher_is_vis = (tex_vis_mean >= tex_ir_mean).view(-1, 1, 1, 1)
            v_teacher = torch.where(teacher_is_vis, v_vis, v_ir)
            v_student = torch.where(teacher_is_vis, v_ir, v_vis)
            w_teacher = torch.where(teacher_is_vis, w_vis, w_ir)
            l_stu = mutual_supervision_loss(v_teacher, v_student, w_teacher, mask)
            loss = l_sup + lam_c * l_cons + lam_m * l_stu

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if float(tcfg.get("grad_clip", 1.0)) > 0:
                torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("grad_clip", 1.0)))
            opt.step()
            sums["loss"] += float(loss.item()); sums["sup"] += float(l_sup.item())
            sums["cons"] += float(l_cons.item()); sums["stu"] += float(l_stu.item())
            steps += 1
        val_metrics = evaluate_dataset(model, val_loader, device)
        lr_sched.step()
        row = {"epoch": epoch, **{k: v / max(steps, 1) for k, v in sums.items()}, "val_mae": val_metrics["mae"]}
        history.append(row)
        print(f"[source] epoch {epoch}/{epochs} " + " ".join(f"{k}={v:.5f}" for k, v in row.items() if k != "epoch"))

    out_dir = Path(tcfg.get("output_dir", "outputs/smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = tcfg.get("source_ckpt", str(out_dir / "source.pt"))
    save_checkpoint(ckpt, model, cfg, extra={"stage": "source_pretraining", "history": history})
    save_json(out_dir / "source_metrics.json", {"history": history, "final_val": evaluate_dataset(model, val_loader, device)})
    print(f"[source] saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()