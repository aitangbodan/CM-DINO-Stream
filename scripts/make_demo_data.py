"""Generate synthetic demo data (or inspect the manifest schema)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cm_dino_stream.data.synthetic import generate_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source-train", type=int, default=16)
    ap.add_argument("--source-val", type=int, default=4)
    ap.add_argument("--source-test", type=int, default=4)
    ap.add_argument("--target-unlabeled", type=int, default=8)
    ap.add_argument("--target-test", type=int, default=4)
    args = ap.parse_args()
    stats = generate_dataset(args.out, image_size=args.image_size, seed=args.seed,
                             n_source_train=args.source_train, n_source_val=args.source_val,
                             n_source_test=args.source_test, n_target_unlabeled=args.target_unlabeled,
                             n_target_test=args.target_test)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()