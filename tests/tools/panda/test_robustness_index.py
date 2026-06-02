"""Unit tests for tools/panda/robustness_index.py."""

import numpy as np
import pytest

from robustness_index import robustness_index


def _make_cluster_embeddings(labels: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Return 2-D embeddings tightly clustered by label (+ optional isotropic noise)."""
    rng = np.random.default_rng(seed)
    d = 16
    class_centres = {c: rng.standard_normal(d) for c in np.unique(labels)}
    embs = np.stack([class_centres[y] for y in labels], axis=0).astype(np.float32)
    if noise > 0:
        embs += rng.standard_normal(embs.shape).astype(np.float32) * noise
    return embs


class TestRobustnessIndex:
    def test_perfect_bio_separation_gives_high_ri(self):
        """When embeddings cluster by bio label, RI >> 1."""
        n_per_class = 20
        n_bio = 6
        n_conf = 2
        bio = np.repeat(np.arange(n_bio), n_per_class)
        conf = np.tile(np.arange(n_conf), len(bio) // n_conf + 1)[: len(bio)]
        embs = _make_cluster_embeddings(bio, noise=0.01)

        result = robustness_index(embs, bio, conf, k=10)
        assert result["ri"] > 1.5, f"Expected RI >> 1 for bio-clustered embeddings, got {result['ri']:.3f}"

    def test_perfect_confound_separation_gives_low_ri(self):
        """When embeddings cluster by confound label, RI << 1."""
        n_per_class = 30
        n_bio = 6
        n_conf = 2
        conf = np.repeat(np.arange(n_conf), n_per_class * (n_bio // n_conf + 1))[: n_bio * n_per_class]
        bio = np.tile(np.arange(n_bio), n_per_class)
        embs = _make_cluster_embeddings(conf, noise=0.01)

        result = robustness_index(embs, bio, conf, k=10)
        assert result["ri"] < 0.5, f"Expected RI << 1 for conf-clustered embeddings, got {result['ri']:.3f}"

    def test_random_embeddings_ri_near_class_ratio(self):
        """Random embeddings → RI ≈ n_conf / n_bio (class-ratio baseline)."""
        rng = np.random.default_rng(42)
        n = 300
        n_bio = 6
        n_conf = 2
        bio = rng.integers(0, n_bio, size=n)
        conf = rng.integers(0, n_conf, size=n)
        embs = rng.standard_normal((n, 32)).astype(np.float32)

        result = robustness_index(embs, bio, conf, k=20)
        expected = n_conf / n_bio  # ≈ 0.333
        assert abs(result["ri"] - expected) < 0.15, (
            f"Expected RI ≈ {expected:.3f} for random embeddings, got {result['ri']:.3f}"
        )

    def test_result_keys(self):
        """Return dict has the expected keys."""
        embs = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
        bio = np.zeros(20, dtype=int)
        conf = np.zeros(20, dtype=int)
        result = robustness_index(embs, bio, conf, k=3)
        assert set(result) == {"ri", "bio_hits", "conf_hits", "k", "n_slides"}

    def test_k_reflected_in_result(self):
        """The returned k matches the input k."""
        embs = np.random.default_rng(0).standard_normal((10, 4)).astype(np.float32)
        bio = np.arange(10)
        conf = np.zeros(10, dtype=int)
        for k in (1, 5, 9):
            assert robustness_index(embs, bio, conf, k=k)["k"] == k

    def test_n_slides_reflected_in_result(self):
        """The returned n_slides matches the number of input embeddings."""
        n = 15
        embs = np.random.default_rng(0).standard_normal((n, 4)).astype(np.float32)
        bio = np.zeros(n, dtype=int)
        conf = np.zeros(n, dtype=int)
        assert robustness_index(embs, bio, conf, k=3)["n_slides"] == n

    def test_hit_counts_bounded(self):
        """Bio/conf hit totals cannot exceed n * k."""
        n, k = 30, 5
        embs = np.random.default_rng(1).standard_normal((n, 8)).astype(np.float32)
        bio = np.random.default_rng(1).integers(0, 3, size=n)
        conf = np.random.default_rng(1).integers(0, 2, size=n)
        result = robustness_index(embs, bio, conf, k=k)
        assert result["bio_hits"] <= n * k
        assert result["conf_hits"] <= n * k
