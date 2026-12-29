#!/usr/bin/env python3
"""Score the test clips with the asymmetric memory and report the official score.

  python scripts/run_scoring.py --cache caches/beats --eval-list eval_data_list_2025.csv --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from amr.constants import DEV_MACHINES, EVAL_MACHINES  # noqa: E402
from amr.data import load_eval_truth, load_features, split_source_target, test_labels  # noqa: E402
from amr.metrics import machine_metrics, machine_omega, omega  # noqa: E402
from amr.scoring import score_machine  # noqa: E402


def score(cache: Path, split: str, machine: str):
    train3, train_files = load_features(cache, split, machine, "train")
    test3, files = load_features(cache, split, machine, "test")
    src3, tgt3 = split_source_target(train3, train_files)
    return score_machine(src3, tgt3, test3), files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="feature cache from extract_features.py")
    ap.add_argument("--eval-list", help="official eval_data_list_2025.csv (needed for the eval split)")
    ap.add_argument("--splits", nargs="+", default=["dev", "eval"], choices=["dev", "eval"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if "eval" in args.splits and not args.eval_list:
        ap.error("the eval split needs --eval-list (use --splits dev to score the development set only)")

    truth = load_eval_truth(Path(args.eval_list)) if args.eval_list else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report = {}
    for split in args.splits:
        rows = []
        for m in DEV_MACHINES if split == "dev" else EVAL_MACHINES:
            scores, files = score(Path(args.cache), split, m)
            with (out / f"anomaly_score_{split}_{m}.csv").open("w", newline="") as f:
                csv.writer(f).writerows((fn, f"{s:.6f}") for fn, s in zip(files, scores))
            pm = machine_metrics(scores, *test_labels(split, m, files, truth))
            rows.append({"machine": m, **pm, "omega": machine_omega(pm)})
        report[split] = {"omega": omega(rows), "per_machine": rows}
        print(f"{split}: official score {100 * report[split]['omega']:.1f}%", flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
