#!/usr/bin/env python3
"""Extract frozen BEATs features for one split.

  python scripts/extract_features.py --data-root data/dcase2025t2 \
      --checkpoint BEATs_iter3.pt --split dev --out caches/beats
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from amr.constants import DEV_MACHINES, EVAL_MACHINES  # noqa: E402
from amr.features import extract, load_beats  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder with dev_data/raw and eval_data/raw")
    ap.add_argument("--checkpoint", required=True, help="BEATs_iter3.pt")
    ap.add_argument("--split", required=True, choices=["dev", "eval"])
    ap.add_argument("--out", required=True, help="cache folder")
    ap.add_argument("--machines", nargs="+", help="subset of machine types (default: all)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_beats(Path(args.checkpoint), device)
    raw = Path(args.data_root) / f"{args.split}_data" / "raw"
    out = Path(args.out)
    (out / "file_lists").mkdir(parents=True, exist_ok=True)

    machines = args.machines or (DEV_MACHINES if args.split == "dev" else EVAL_MACHINES)
    for m in machines:
        for subset in ("train", "test"):
            paths = sorted((raw / m / subset).glob("*.wav"))
            if not paths:
                raise FileNotFoundError(f"no wav files under {raw / m / subset}")
            feats = extract(model, paths, device, args.batch)
            stem = f"{args.split}_{m}_{subset}"
            np.savez_compressed(out / f"{stem}_pooled.npz", max=feats)
            (out / "file_lists" / f"{stem}_files.txt").write_text("\n".join(p.name for p in paths))
            print(f"{stem}: {feats.shape}", flush=True)


if __name__ == "__main__":
    main()
