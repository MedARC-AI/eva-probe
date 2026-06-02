#!/usr/bin/env python3
"""Compute the Robustness Index (RI) on PANDA slide-level embeddings.

Implements the Robustness Index from de Jong et al. (arXiv:2501.18055):

    R_k = Σ_i Σ_{j∈kNN(i)} 𝟙(y_j = y_i) / Σ_i Σ_{j∈kNN(i)} 𝟙(c_j = c_i)

where y = ISUP grade (biological label) and c = data_provider (confound label).

RI > 1 means biological signal (ISUP grade) dominates the confound (acquisition site).
RI < 1 means site dominates. RI = 1 means equal representation in embedding space.

With only 2 confound classes (Radboud/Karolinska) vs 6 bio classes (ISUP 0-5),
random embeddings yield RI ≈ 0.33, not 1.0.  Compare against this baseline.

Usage:
    python tools/panda/robustness_index.py \
        --embeddings-root data/embeddings/openmidnight/panda \
        --data-root /block/eva-data/panda/prostate-cancer-grade-assessment
"""

import argparse
import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors


def load_slide_embeddings(manifest: pd.DataFrame, embeddings_root: str) -> np.ndarray:
    """Mean-pool patch embeddings for each WSI.

    Each .pt file contains either a list of 1-D patch tensors or a 2-D tensor
    (N_patches × D).  Zero-padding is never present in the raw files — padding
    is applied only at training time by Pad2DTensor.

    Returns:
        Float32 array of shape (n_slides, D).
    """
    slide_embs = []
    for _, row in manifest.iterrows():
        path = os.path.join(embeddings_root, row["embeddings"])
        patches = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(patches, list):
            patches = torch.stack(patches, dim=0)  # (N, D)
        slide_embs.append(patches.float().mean(dim=0).numpy())
    return np.stack(slide_embs)


def robustness_index(
    embeddings: np.ndarray,
    bio_labels: np.ndarray,
    conf_labels: np.ndarray,
    k: int = 50,
    n_jobs: int = -1,
) -> dict:
    """Compute the Robustness Index (de Jong et al., arXiv:2501.18055).

    Args:
        embeddings: (n, d) slide-level feature vectors.
        bio_labels: (n,) biological labels (ISUP grade, integer).
        conf_labels: (n,) confound labels (data_provider, any hashable).
        k: Number of nearest neighbours; paper uses k=50.
        n_jobs: Parallelism for sklearn kNN (-1 = all cores).

    Returns:
        Dict with keys ri, bio_hits, conf_hits, k, n_slides.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=n_jobs)
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)
    neighbor_idx = indices[:, 1:]  # (n, k) — skip self at column 0

    bio_labels = np.asarray(bio_labels)
    conf_labels = np.asarray(conf_labels)

    bio_hits = int(np.sum(bio_labels[neighbor_idx] == bio_labels[:, None]))
    conf_hits = int(np.sum(conf_labels[neighbor_idx] == conf_labels[:, None]))

    ri = bio_hits / conf_hits if conf_hits > 0 else float("nan")
    return {
        "ri": ri,
        "bio_hits": bio_hits,
        "conf_hits": conf_hits,
        "k": k,
        "n_slides": len(embeddings),
    }


def load_and_merge(
    embeddings_root: str,
    data_root: str,
    split: Optional[str] = None,
) -> pd.DataFrame:
    """Load manifest and join with PANDA annotation labels.

    Args:
        embeddings_root: Directory containing manifest.csv and .pt files.
        data_root: PANDA dataset root containing train_with_noisy_labels.csv.
        split: If given, filter manifest to this split ('train'/'val'/'test').

    Returns:
        DataFrame with columns: wsi_id, embeddings, target, split,
        isup_grade, data_provider.
    """
    manifest = pd.read_csv(os.path.join(embeddings_root, "manifest.csv"))
    manifest = manifest.drop_duplicates(subset="wsi_id").reset_index(drop=True)
    if split is not None:
        manifest = manifest[manifest["split"] == split].reset_index(drop=True)

    annotations = pd.read_csv(
        os.path.join(data_root, "train_with_noisy_labels.csv"), index_col="image_id"
    )
    manifest = manifest.join(
        annotations[["isup_grade", "data_provider"]], on="wsi_id", how="inner"
    )
    return manifest.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings-root", required=True, help="Dir with manifest.csv and .pt files")
    parser.add_argument("--data-root", required=True, help="PANDA dataset root")
    parser.add_argument("-k", type=int, default=50, help="kNN neighbours (default: 50)")
    parser.add_argument("--split", default=None, help="Restrict to split: train/val/test (default: all)")
    args = parser.parse_args()

    manifest = load_and_merge(args.embeddings_root, args.data_root, split=args.split)

    n_bio = manifest["isup_grade"].nunique()
    n_conf = manifest["data_provider"].nunique()
    print(f"Slides  : {len(manifest)}")
    print(f"Bio classes (ISUP grade) : {n_bio}")
    print(f"Confound classes (site)  : {n_conf}")

    # Expected RI under random embeddings ≈ (1/n_bio) / (1/n_conf) = n_conf/n_bio
    # (assuming balanced classes, which is approximate for PANDA)
    random_baseline = n_conf / n_bio
    print(f"Random-embedding baseline: ≈ {random_baseline:.3f}")

    print("\nLoading embeddings ...")
    embeddings = load_slide_embeddings(manifest, args.embeddings_root)

    print(f"Computing RI (k={args.k}) ...")
    result = robustness_index(
        embeddings,
        bio_labels=manifest["isup_grade"].to_numpy(),
        conf_labels=manifest["data_provider"].to_numpy(),
        k=args.k,
    )

    print(f"\nRobustness Index R_{result['k']} = {result['ri']:.4f}")
    print(f"  Bio hits  (ISUP grade) : {result['bio_hits']:,}")
    print(f"  Conf hits (site)       : {result['conf_hits']:,}")
    if result["ri"] > random_baseline:
        print(f"  → RI > baseline ({random_baseline:.3f}): biological signal (ISUP grade) above chance")
    else:
        print(f"  → RI ≤ baseline ({random_baseline:.3f}): no gain over random for biological signal")


if __name__ == "__main__":
    main()
