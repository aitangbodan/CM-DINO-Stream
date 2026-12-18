"""Unit-scale checks that do not require real datasets."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.config import load_config
from cm_dino_stream.model import build_model
from cm_dino_stream.branches import run_branch, tiled_inference
from cm_dino_stream.losses import source_supervised_loss, consistency_loss, mutual_supervision_loss, weighted_self_training_loss
from cm_dino_stream.physics import texture_confidence, forward_backward_confidence, power_law_profile_term, screening_mask
from cm_dino_stream.scheduler import DisplacementErrorModel, LagrangianRouter


def main() -> None:
    cfg = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    x = torch.randn(2, 3, 64, 64)
    y = model(x)
    assert tuple(y.shape) == (2, 2, 16, 16), y.shape
    for k, s in cfg["model"]["branches"].items():
        b = run_branch(model, x[:1], s)
        assert tuple(b.shape) == (1, 2, 16, 16), (k, b.shape)
    tile = tiled_inference(model, x[:1], tile_size=32, overlap=8, scale_factor=1.0)
    assert tuple(tile.shape) == (1, 2, 16, 16), tile.shape

    mask = torch.ones(2, 1, 16, 16)
    label = torch.randn(2, 2, 16, 16)
    v = model(x)
    l_sup = source_supervised_loss(v, v, label, mask)
    l_cons = consistency_loss(v, v, mask, "l1")
    assert float(l_sup.detach()) >= 0 and float(l_cons.detach()) == 0.0
    c_tex = texture_confidence(x)
    assert c_tex.shape == (2, 1, 64, 64) and float(c_tex.min()) >= 0 and float(c_tex.max()) <= 1
    c_fb, err = forward_backward_confidence(x, x, iterations=2)
    assert c_fb.shape == (2, 1, 64, 64) and float(err.max()) < 1e-4
    c_pl = power_law_profile_term(v, mask)
    assert c_pl.shape == (2, 1, 16, 16)
    l_stu = mutual_supervision_loss(v, v, torch.ones_like(mask), mask)
    assert float(l_stu.detach()) == 0.0
    l_self = weighted_self_training_loss(v, v.detach(), c_pl, mask)
    assert float(l_self.detach()) >= 0.0
    sm = screening_mask(c_fb, v, depth=0.3)
    assert sm.shape == (2, 1, 16, 16)
    # construct a uniform subcritical field (Fr<0.5, CV_lat=0, FB=1) -> screening must pass
    v_uniform = torch.full((1, 2, 16, 16), 0.1)
    fb_ok = torch.ones(1, 1, 16, 16)
    assert float(screening_mask(fb_ok, v_uniform, depth=0.3).mean()) == 1.0
    v_super = torch.full((1, 2, 16, 16), 5.0)
    assert float(screening_mask(fb_ok, v_super, depth=0.3).mean()) == 0.0

    em = DisplacementErrorModel(0.2, 0.0125)
    assert abs(em.dp_star - 4.0) < 1e-6
    lo, hi = em.robust_interval(1.25)
    assert abs(lo - 2.0) < 1e-5 and abs(hi - 8.0) < 1e-5, (lo, hi)
    assert abs(em.branch_ratio(4.0, 2.0) - 1.25) < 1e-6
    n = em.frame_step(0.4, 0.0005, 30.0, 25.0)
    assert 1.0 <= n <= 8.0
    router = LagrangianRouter(16.6, {"S": 6.0, "M": 9.5, "H": 15.0})
    choice, info = router.route(torch.tensor([[0.125, 0.075, 0.125]]))
    assert int(choice[0]) == 1, (choice, info)
    print("UNIT TESTS PASSED")


if __name__ == "__main__":
    main()