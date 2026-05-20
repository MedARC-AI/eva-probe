import pandas as pd
import pytest

from aggregate_kfold_results import read_test_metric

METRIC = "test/MulticlassCohenKappa"


class TestReadTestMetric:
    def test_returns_last_nonnull_value(self, tmp_path):
        fold_dir = tmp_path / "version_0"
        fold_dir.mkdir()
        df = pd.DataFrame({METRIC: [float("nan"), float("nan"), 0.85, float("nan")]})
        df.to_csv(fold_dir / "metrics.csv", index=False)
        result = read_test_metric(str(tmp_path), METRIC)
        assert result == pytest.approx(0.85)

    def test_returns_last_value_when_multiple_nonnull(self, tmp_path):
        fold_dir = tmp_path / "version_0"
        fold_dir.mkdir()
        df = pd.DataFrame({METRIC: [0.70, float("nan"), 0.82]})
        df.to_csv(fold_dir / "metrics.csv", index=False)
        result = read_test_metric(str(tmp_path), METRIC)
        assert result == pytest.approx(0.82)

    def test_returns_none_when_directory_missing(self, tmp_path):
        result = read_test_metric(str(tmp_path / "nonexistent"), METRIC)
        assert result is None

    def test_returns_none_when_metrics_csv_missing(self, tmp_path):
        (tmp_path / "version_0").mkdir()
        result = read_test_metric(str(tmp_path), METRIC)
        assert result is None

    def test_returns_none_when_metric_column_absent(self, tmp_path):
        fold_dir = tmp_path / "version_0"
        fold_dir.mkdir()
        df = pd.DataFrame({"train/AverageLoss": [0.5, 0.4], "val/AverageLoss": [0.6, 0.55]})
        df.to_csv(fold_dir / "metrics.csv", index=False)
        result = read_test_metric(str(tmp_path), METRIC)
        assert result is None

    def test_returns_none_when_all_values_nan(self, tmp_path):
        fold_dir = tmp_path / "version_0"
        fold_dir.mkdir()
        df = pd.DataFrame({METRIC: [float("nan"), float("nan")]})
        df.to_csv(fold_dir / "metrics.csv", index=False)
        result = read_test_metric(str(tmp_path), METRIC)
        assert result is None

    def test_arbitrary_metric_name(self, tmp_path):
        fold_dir = tmp_path / "version_0"
        fold_dir.mkdir()
        df = pd.DataFrame({"test/MulticlassAccuracy": [float("nan"), 0.91]})
        df.to_csv(fold_dir / "metrics.csv", index=False)
        result = read_test_metric(str(tmp_path), "test/MulticlassAccuracy")
        assert result == pytest.approx(0.91)
