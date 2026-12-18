"""End-to-end CPU smoke test: data generation -> source training -> self-training -> evaluation -> inference."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> None:
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=str(ROOT), check=True)


def main() -> None:
    run([str(ROOT / "tests" / "test_units.py")])
    run([str(ROOT / "scripts" / "make_demo_data.py"), "--out", "data/demo", "--image-size", "64", "--seed", "42"])
    run([str(ROOT / "scripts" / "train_source.py"), "--config", "configs/smoke_cpu.yaml"])
    run([str(ROOT / "scripts" / "self_train.py"), "--config", "configs/smoke_cpu.yaml", "--checkpoint", "outputs/smoke/source.pt"])
    run([str(ROOT / "scripts" / "evaluate.py"), "--config", "configs/smoke_cpu.yaml", "--checkpoint", "outputs/smoke/target.pt", "--branch", "M", "--output", "outputs/smoke/eval_M.json"])
    run([str(ROOT / "scripts" / "evaluate.py"), "--config", "configs/smoke_cpu.yaml", "--checkpoint", "outputs/smoke/target.pt", "--branch", "auto", "--output", "outputs/smoke/eval_auto.json"])
    run([str(ROOT / "scripts" / "infer.py"), "--config", "configs/smoke_cpu.yaml", "--checkpoint", "outputs/smoke/target.pt",
         "--image", "data/demo/images/target_test/0000_image.png", "--next", "data/demo/images/target_test/0000_next.png",
         "--out", "outputs/smoke/infer_velocity.npy", "--preview", "outputs/smoke/infer_preview.png"])
    for p in ["outputs/smoke/source.pt", "outputs/smoke/target.pt", "outputs/smoke/eval_M.json", "outputs/smoke/eval_auto.json", "outputs/smoke/infer_velocity.npy"]:
        assert (ROOT / p).exists(), f"missing output: {p}"
    em = json.loads((ROOT / "outputs/smoke/eval_M.json").read_text(encoding="utf-8"))
    ea = json.loads((ROOT / "outputs/smoke/eval_auto.json").read_text(encoding="utf-8"))
    st = json.loads((ROOT / "outputs/smoke/self_train_metrics.json").read_text(encoding="utf-8"))
    assert st["history"][-1]["weight_sum"] > 0.0, "self-training weights were all screened out"
    assert em["mae"] == em["mae"] and ea["mae"] == ea["mae"], "non-finite MAE"
    print("\nSMOKE TEST PASSED")
    print("eval branch M:", em)
    print("eval auto:", {k: v for k, v in ea.items() if k != "branches"}, "branches:", ea.get("branches"))


if __name__ == "__main__":
    main()