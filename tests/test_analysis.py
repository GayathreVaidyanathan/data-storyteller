import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.analysis import compute_eda_stats, generate_narrative


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_df():
    np.random.seed(42)
    df = pd.DataFrame({
        "age":      np.random.normal(35, 10, 100).clip(18, 80),
        "income":   np.random.exponential(50000, 100),
        "score":    np.random.uniform(0, 100, 100),
        "category": np.random.choice(["A", "B", "C"], 100),
        "region":   np.random.choice(["North", "South", "East"], 100),
    })
    return df


@pytest.fixture
def df_with_missing(sample_df):
    df = sample_df.copy()
    df.loc[np.random.choice(100, 15, replace=False), "income"] = np.nan
    df.loc[np.random.choice(100, 5,  replace=False), "age"]    = np.nan
    return df


@pytest.fixture
def stats(sample_df):
    return compute_eda_stats(sample_df)


@pytest.fixture
def stats_with_missing(df_with_missing):
    return compute_eda_stats(df_with_missing)


# ── compute_eda_stats ─────────────────────────────────────────────────────────
class TestComputeEdaStats:

    def test_row_col_counts(self, sample_df, stats):
        assert stats["n_rows"] == 100
        assert stats["n_cols"] == 5

    def test_numeric_categorical_split(self, stats):
        assert stats["n_numeric"] == 3
        assert stats["n_categorical"] == 2

    def test_no_missing_clean_df(self, stats):
        assert stats["missing_pct"] == 0.0

    def test_missing_detected(self, stats_with_missing):
        assert stats_with_missing["missing_pct"] > 0

    def test_missing_per_col_income(self, stats_with_missing):
        assert stats_with_missing["missing_per_col"]["income"] > 0

    def test_correlation_matrix_shape(self, stats):
        corr = stats["corr_matrix"]
        assert corr is not None
        assert corr.shape == (3, 3)

    def test_correlation_method_spearman(self, sample_df):
        stats = compute_eda_stats(sample_df, corr_method="spearman")
        assert stats["corr_matrix"] is not None

    def test_top_correlations_sorted(self, stats):
        pairs = stats["top_correlations"]
        if len(pairs) > 1:
            for i in range(len(pairs) - 1):
                assert abs(pairs[i][2]) >= abs(pairs[i + 1][2])

    def test_outlier_counts_are_ints(self, stats):
        for col, count in stats["outlier_counts"].items():
            assert isinstance(count, int)
            assert count > 0

    def test_column_profiles_index(self, sample_df, stats):
        profile = stats["column_profiles"]
        assert set(sample_df.columns) == set(profile.index)

    def test_column_profiles_has_expected_cols(self, stats):
        profile = stats["column_profiles"]
        for col in ["dtype", "missing_%", "unique", "unique_%"]:
            assert col in profile.columns

    def test_duplicates_zero_clean_df(self, stats):
        assert stats["duplicates"] == 0

    def test_duplicates_detected(self, sample_df):
        df_with_dupes = pd.concat([sample_df, sample_df.iloc[:10]], ignore_index=True)
        stats = compute_eda_stats(df_with_dupes)
        assert stats["duplicates"] == 10

    def test_skewed_cols_threshold(self, stats):
        for col, skew in stats["skewed_cols"].items():
            assert abs(skew) > 1

    def test_quick_insights_is_list(self, stats):
        assert isinstance(stats["quick_insights"], list)

    def test_single_numeric_col(self):
        df = pd.DataFrame({"x": np.random.normal(0, 1, 50)})
        stats = compute_eda_stats(df)
        assert stats["corr_matrix"] is None
        assert stats["top_correlations"] == []

    def test_all_categorical(self):
        df = pd.DataFrame({"a": ["x", "y"] * 50, "b": ["p", "q"] * 50})
        stats = compute_eda_stats(df)
        assert stats["n_numeric"] == 0
        assert stats["corr_matrix"] is None

    def test_empty_dataframe(self):
        df = pd.DataFrame({"a": [], "b": []})
        stats = compute_eda_stats(df)
        assert stats["n_rows"] == 0


# ── generate_narrative ────────────────────────────────────────────────────────
class TestGenerateNarrative:

    def test_returns_string(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "test.csv")
        assert isinstance(result, str)

    def test_contains_filename(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "my_data.csv")
        assert "My Data" in result

    def test_contains_row_count(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "test.csv")
        assert "100" in result

    def test_mentions_missing_when_present(self, df_with_missing, stats_with_missing):
        result = generate_narrative(df_with_missing, stats_with_missing, "test.csv")
        assert "missing" in result.lower() or "complete" in result.lower()

    def test_clean_data_message(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "test.csv")
        assert "clean" in result.lower() or "complete" in result.lower()

    def test_mentions_correlation(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "test.csv")
        if stats["top_correlations"]:
            assert "correlated" in result.lower()

    def test_mentions_duplicates_when_present(self, sample_df):
        df_dupes = pd.concat([sample_df, sample_df.iloc[:5]], ignore_index=True)
        stats = compute_eda_stats(df_dupes)
        result = generate_narrative(df_dupes, stats, "test.csv")
        assert "duplicate" in result.lower()

    def test_closing_line_present(self, sample_df, stats):
        result = generate_narrative(sample_df, stats, "test.csv")
        assert "overall" in result.lower()