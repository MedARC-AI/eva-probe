import pandas as pd
import pytest

from generate_manifests import cross_site_fold_split_map, kfold_split_map


@pytest.fixture
def sample_df():
    """Synthetic PANDA-like DataFrame with two providers and stratifiable grades.

    120 Radboud + 100 Karolinska slides gives ≥16 slides per grade in each
    site, which is enough for StratifiedKFold(n_splits=10) in both directions.
    """
    n_radboud, n_karolinska = 120, 100
    n = n_radboud + n_karolinska
    data = {
        "data_provider": ["radboud"] * n_radboud + ["karolinska"] * n_karolinska,
        "isup_grade": [i % 6 for i in range(n)],
    }
    return pd.DataFrame(data, index=[f"slide_{i:03d}" for i in range(n)])


class TestCrossSiteFoldSplitMap:
    def test_test_set_is_entire_other_site(self, sample_df):
        split_map = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        test_ids = {k for k, v in split_map.items() if v == "test"}
        karolinska_ids = set(sample_df[sample_df["data_provider"] == "karolinska"].index)
        assert test_ids == karolinska_ids

    def test_train_val_from_training_site_only(self, sample_df):
        split_map = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        radboud_ids = set(sample_df[sample_df["data_provider"] == "radboud"].index)
        train_ids = {k for k, v in split_map.items() if v == "train"}
        val_ids = {k for k, v in split_map.items() if v == "val"}
        assert train_ids.issubset(radboud_ids)
        assert val_ids.issubset(radboud_ids)

    def test_no_overlap_between_splits(self, sample_df):
        split_map = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        train_ids = {k for k, v in split_map.items() if v == "train"}
        val_ids = {k for k, v in split_map.items() if v == "val"}
        test_ids = {k for k, v in split_map.items() if v == "test"}
        assert not train_ids & val_ids
        assert not train_ids & test_ids
        assert not val_ids & test_ids

    def test_held_out_fold_excluded_from_split_map(self, sample_df):
        # The 1/10 held-out Radboud fold is intentionally excluded from the
        # split_map; only 9/10 of training-site slides are used per fold.
        split_map = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        radboud_ids = sample_df[sample_df["data_provider"] == "radboud"].index
        assigned_radboud = {k for k, v in split_map.items() if v in ("train", "val")}
        assert abs(len(assigned_radboud) / len(radboud_ids) - 0.9) < 0.05

    def test_val_ratio_approximately_correct(self, sample_df):
        split_map = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        radboud_ids = sample_df[sample_df["data_provider"] == "radboud"].index
        val_ids = [k for k, v in split_map.items() if v == "val"]
        # val ≈ (1/9) × (9/10) × |radboud| = (1/10) × |radboud|
        assert abs(len(val_ids) / len(radboud_ids) - 0.1) < 0.05

    def test_different_folds_produce_different_train_splits(self, sample_df):
        split0 = cross_site_fold_split_map(sample_df, "radboud", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        split1 = cross_site_fold_split_map(sample_df, "radboud", fold=1, n_folds=10, val_ratio=1/9, seed=42)
        train0 = {k for k, v in split0.items() if v == "train"}
        train1 = {k for k, v in split1.items() if v == "train"}
        assert train0 != train1

    def test_test_set_constant_across_folds(self, sample_df):
        # Cross-site: all other-site slides are always test regardless of fold
        test_sets = []
        for fold in range(10):
            split_map = cross_site_fold_split_map(sample_df, "radboud", fold=fold, n_folds=10, val_ratio=1/9, seed=42)
            test_sets.append(frozenset(k for k, v in split_map.items() if v == "test"))
        assert len(set(test_sets)) == 1

    def test_reverse_direction(self, sample_df):
        split_map = cross_site_fold_split_map(sample_df, "karolinska", fold=0, n_folds=10, val_ratio=1/9, seed=42)
        test_ids = {k for k, v in split_map.items() if v == "test"}
        radboud_ids = set(sample_df[sample_df["data_provider"] == "radboud"].index)
        assert test_ids == radboud_ids


class TestKfoldSplitMap:
    def test_each_slide_is_test_exactly_once(self, sample_df):
        test_id_counts: dict = {}
        for fold in range(10):
            split_map = kfold_split_map(sample_df, fold=fold, n_folds=10, val_ratio=1/9, seed=42)
            for slide_id, split in split_map.items():
                if split == "test":
                    test_id_counts[slide_id] = test_id_counts.get(slide_id, 0) + 1
        assert set(test_id_counts.keys()) == set(sample_df.index)
        assert all(v == 1 for v in test_id_counts.values())

    def test_no_overlap_between_splits(self, sample_df):
        split_map = kfold_split_map(sample_df, fold=0, n_folds=10, val_ratio=1/9, seed=42)
        train_ids = {k for k, v in split_map.items() if v == "train"}
        val_ids = {k for k, v in split_map.items() if v == "val"}
        test_ids = {k for k, v in split_map.items() if v == "test"}
        assert not train_ids & val_ids
        assert not train_ids & test_ids
        assert not val_ids & test_ids

    def test_all_slides_assigned(self, sample_df):
        split_map = kfold_split_map(sample_df, fold=0, n_folds=10, val_ratio=1/9, seed=42)
        assert set(split_map.keys()) == set(sample_df.index)

    def test_test_size_approximately_one_tenth(self, sample_df):
        split_map = kfold_split_map(sample_df, fold=0, n_folds=10, val_ratio=1/9, seed=42)
        test_ids = {k for k, v in split_map.items() if v == "test"}
        assert abs(len(test_ids) / len(sample_df) - 0.1) < 0.05

    def test_val_size_approximately_one_tenth(self, sample_df):
        split_map = kfold_split_map(sample_df, fold=0, n_folds=10, val_ratio=1/9, seed=42)
        val_ids = {k for k, v in split_map.items() if v == "val"}
        # val = (1/9) × (9/10) × total = (1/10) × total
        assert abs(len(val_ids) / len(sample_df) - 0.1) < 0.05

    def test_different_folds_produce_different_test_splits(self, sample_df):
        split0 = kfold_split_map(sample_df, fold=0, n_folds=10, val_ratio=1/9, seed=42)
        split1 = kfold_split_map(sample_df, fold=1, n_folds=10, val_ratio=1/9, seed=42)
        test0 = {k for k, v in split0.items() if v == "test"}
        test1 = {k for k, v in split1.items() if v == "test"}
        assert test0 != test1

    def test_reproducible_with_same_seed(self, sample_df):
        split_a = kfold_split_map(sample_df, fold=3, n_folds=10, val_ratio=1/9, seed=42)
        split_b = kfold_split_map(sample_df, fold=3, n_folds=10, val_ratio=1/9, seed=42)
        assert split_a == split_b
