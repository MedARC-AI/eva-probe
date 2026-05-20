#!/usr/bin/env python3
"""Aggregate k-fold PANDA evaluation results into mean ± std.

Each fold's CSVLogger writes to {log_dir}/fold_{N}/version_0/metrics.csv.
The final test metrics appear as non-NaN entries after the fit/test phase.

Works for both the k-fold and cross-site scenarios since both share the
fold_{N}/version_0/metrics.csv output structure.

Usage:
    python tools/panda/aggregate_kfold_results.py --log-dir logs/openmidnight/kfold
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd


def read_test_metric(fold_dir: str, metric: str) -> float | None:
    pattern = os.path.join(fold_dir, "version_0", "metrics.csv")
    matches = glob.glob(pattern)
    if not matches:
        return None
    df = pd.read_csv(matches[0])
    if metric not in df.columns:
        return None
    values = df[metric].dropna()
    return float(values.iloc[-1]) if not values.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", required=True, help="Directory containing fold_0..fold_N subdirs")
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--metric", default="test/MulticlassCohenKappa")
    args = parser.parse_args()

    results = []
    for fold in range(args.n_folds):
        fold_dir = os.path.join(args.log_dir, f"fold_{fold}")
        value = read_test_metric(fold_dir, args.metric)
        if value is None:
            print(f"  fold {fold}: missing")
        else:
            print(f"  fold {fold}: {value:.4f}")
            results.append(value)

    if not results:
        print("No results found.")
        return

    arr = np.array(results)
    print(f"\n{args.metric} ({len(arr)}/{args.n_folds} folds)")
    print(f"Mean ± Std : {arr.mean():.3f} ± {arr.std():.3f}")
    print(f"Min / Max  : {arr.min():.3f} / {arr.max():.3f}")


if __name__ == "__main__":
    main()
