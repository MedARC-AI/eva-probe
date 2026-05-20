#!/usr/bin/env python3
"""Generate scenario-specific manifests for PANDA cross-site and k-fold evaluation.

Run once after the base embedding extraction (panda_offline.yaml predict phase) completes.
All scenario manifests are written into the same embeddings directory as the base manifest.

Usage:
    python tools/panda/generate_manifests.py \
        --embeddings-root data/embeddings/openmidnight/panda \
        --data-root /block/eva-data/panda/prostate-cancer-grade-assessment
"""

import argparse
import os

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def load_filtered_annotations(data_root: str) -> pd.DataFrame:
    path = os.path.join(data_root, "train_with_noisy_labels.csv")
    df = pd.read_csv(path, index_col="image_id")
    # Match _filter_noisy_labels: keep slides where noise_ratio_10 != 0
    return df[df["noise_ratio_10"] != 0]


def write_manifest(base: pd.DataFrame, split_map: dict, output_path: str) -> None:
    out = base.copy()
    out["split"] = out["wsi_id"].map(split_map)
    out = out.dropna(subset=["split"])
    out.to_csv(output_path, index=False)
    counts = out["split"].value_counts().to_dict()
    print(f"  {os.path.basename(output_path)}: {counts}")


def cross_site_fold_split_map(
    df: pd.DataFrame, train_provider: str, fold: int, n_folds: int, val_ratio: float, seed: int
) -> dict:
    """10-fold CV within training site; all slides from other site are always test."""
    train_site_ids = df[df["data_provider"] == train_provider].index.tolist()
    test_site_ids = df[df["data_provider"] != train_provider].index.tolist()
    train_site_targets = df.loc[train_site_ids, "isup_grade"].tolist()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    trainval_idx, _ = list(skf.split(train_site_ids, train_site_targets))[fold]

    trainval_ids = [train_site_ids[i] for i in trainval_idx]
    tr_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=val_ratio,
        stratify=[train_site_targets[i] for i in trainval_idx],
        random_state=seed,
    )
    return {
        **{i: "train" for i in tr_ids},
        **{i: "val" for i in val_ids},
        **{i: "test" for i in test_site_ids},
    }


def kfold_split_map(
    df: pd.DataFrame, fold: int, n_folds: int, val_ratio: float, seed: int
) -> dict:
    all_ids = df.index.tolist()
    all_targets = df["isup_grade"].tolist()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    trainval_idx, test_idx = list(skf.split(all_ids, all_targets))[fold]
    test_ids = [all_ids[i] for i in test_idx]
    trainval_ids = [all_ids[i] for i in trainval_idx]
    tr_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=val_ratio,
        stratify=[all_targets[i] for i in trainval_idx],
        random_state=seed,
    )
    return {
        **{i: "train" for i in tr_ids},
        **{i: "val" for i in val_ids},
        **{i: "test" for i in test_ids},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--val-ratio-cross-site", type=float, default=1/9)
    parser.add_argument("--val-ratio-kfold", type=float, default=1/9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = pd.read_csv(os.path.join(args.embeddings_root, "manifest.csv"))
    df = load_filtered_annotations(args.data_root)
    print(f"Noise-filtered slides: {len(df)} (Radboud: {(df['data_provider']=='radboud').sum()}, Karolinska: {(df['data_provider']=='karolinska').sum()})")

    print("\nCross-site manifests:")
    for provider in ("radboud", "karolinska"):
        for fold in range(args.n_folds):
            split_map = cross_site_fold_split_map(df, provider, fold, args.n_folds, args.val_ratio_cross_site, args.seed)
            out = os.path.join(args.embeddings_root, f"manifest_cross_site_{provider}_train_fold_{fold}.csv")
            write_manifest(base, split_map, out)

    print("\nK-fold manifests:")
    for fold in range(args.n_folds):
        split_map = kfold_split_map(df, fold, args.n_folds, args.val_ratio_kfold, args.seed)
        out = os.path.join(args.embeddings_root, f"manifest_kfold_fold_{fold}.csv")
        write_manifest(base, split_map, out)

    print(f"\nDone. {2 * args.n_folds + args.n_folds} manifests written to {args.embeddings_root}")


if __name__ == "__main__":
    main()
