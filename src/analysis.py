import pandas as pd
import numpy as np


def compute_eda_stats(df: pd.DataFrame, corr_method: str = "pearson") -> dict:
    """Compute comprehensive EDA statistics for a dataframe."""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["str", "category", "bool"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    # Missing
    missing = df.isnull().sum()
    missing_pct_total = (missing.sum() / (df.shape[0] * df.shape[1])) * 100 if len(df) > 0 else 0.0
    missing_per_col = (missing / len(df) * 100).round(2) if len(df) > 0 else missing * 0.0

    # Correlation
    corr_matrix = None
    top_correlations = []
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(method=corr_method)
        pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                r = corr_matrix.iloc[i, j]
                if not np.isnan(r):
                    pairs.append((numeric_cols[i], numeric_cols[j], round(r, 3)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        top_correlations = pairs[:10]

    # Outliers (IQR method)
    outlier_counts = {}
    for col in numeric_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_out > 0:
            outlier_counts[col] = int(n_out)

    # Skewness
    skewed_cols = {}
    for col in numeric_cols:
        s = df[col].skew()
        if abs(s) > 1:
            skewed_cols[col] = round(s, 2)

    # Column profiles
    profile_rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_miss = int(df[col].isnull().sum())
        miss_pct = round(n_miss / len(df) * 100, 2) if len(df) > 0 else 0.0
        n_unique = int(df[col].nunique())
        unique_pct = round(n_unique / len(df) * 100, 2) if len(df) > 0 else 0.0

        if col in numeric_cols:
            row = {
                "column": col,
                "dtype": dtype,
                "missing_%": miss_pct,
                "unique": n_unique,
                "unique_%": unique_pct,
                "mean": round(df[col].mean(), 4),
                "std": round(df[col].std(), 4),
                "min": round(df[col].min(), 4),
                "median": round(df[col].median(), 4),
                "max": round(df[col].max(), 4),
                "skew": round(df[col].skew(), 3),
            }
        else:
            row = {
                "column": col,
                "dtype": dtype,
                "missing_%": miss_pct,
                "unique": n_unique,
                "unique_%": unique_pct,
                "mean": None,
                "std": None,
                "min": None,
                "median": None,
                "max": None,
                "skew": None,
            }
        profile_rows.append(row)

    profile_df = pd.DataFrame(profile_rows).set_index("column")

    # Quick insights
    quick_insights = []
    if missing_pct_total > 5:
        worst_col = missing_per_col.idxmax()
        quick_insights.append(f"{worst_col} has {missing_per_col.max():.0f}% missing values")
    if top_correlations:
        c1, c2, r = top_correlations[0]
        quick_insights.append(f"Strongest correlation: {c1} ↔ {c2} (r={r})")
    if skewed_cols:
        most_skewed = max(skewed_cols, key=lambda x: abs(skewed_cols[x]))
        quick_insights.append(f"{most_skewed} is highly skewed (skew={skewed_cols[most_skewed]})")
    if outlier_counts:
        worst_out = max(outlier_counts, key=outlier_counts.get)
        quick_insights.append(f"{outlier_counts[worst_out]} outliers detected in {worst_out}")
    dupes = int(df.duplicated().sum())
    if dupes:
        quick_insights.append(f"{dupes:,} duplicate rows found")
    if categorical_cols:
        high_card = [c for c in categorical_cols if df[c].nunique() > 50]
        if high_card:
            quick_insights.append(f"High-cardinality columns: {', '.join(high_card[:3])}")

    return {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "n_numeric": len(numeric_cols),
        "n_categorical": len(categorical_cols),
        "n_datetime": len(datetime_cols),
        "missing_pct": missing_pct_total,
        "missing_per_col": missing_per_col,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "corr_matrix": corr_matrix,
        "top_correlations": top_correlations,
        "outlier_counts": outlier_counts,
        "skewed_cols": skewed_cols,
        "column_profiles": profile_df,
        "quick_insights": quick_insights,
        "duplicates": dupes,
    }


def generate_narrative(df: pd.DataFrame, stats: dict, filename: str) -> str:
    """Generate a plain-English narrative story about the dataset."""

    lines = []
    name = filename.replace(".csv", "").replace("_", " ").replace("-", " ").title()

    # Opening
    lines.append(f"📂  {name}\n")
    lines.append(
        f"This dataset contains {stats['n_rows']:,} records across {stats['n_cols']} columns — "
        f"{stats['n_numeric']} numeric and {stats['n_categorical']} categorical."
    )

    # Missing data
    if stats["missing_pct"] < 1:
        lines.append("The data is remarkably clean with virtually no missing values.")
    elif stats["missing_pct"] < 10:
        top_miss = stats["missing_per_col"].nlargest(3)
        cols_str = ", ".join([f"{c} ({v:.1f}%)" for c, v in top_miss.items() if v > 0])
        lines.append(
            f"Overall data completeness is good ({100 - stats['missing_pct']:.1f}% complete), "
            f"though attention is warranted for: {cols_str}."
        )
    else:
        top_miss = stats["missing_per_col"].nlargest(3)
        cols_str = ", ".join([f"{c} ({v:.1f}%)" for c, v in top_miss.items() if v > 0])
        lines.append(
            f"⚠️  Missing data is a notable concern at {stats['missing_pct']:.1f}% overall. "
            f"The most affected columns are {cols_str}. Imputation or exclusion strategies should be considered."
        )

    # Duplicates
    if stats["duplicates"] > 0:
        lines.append(
            f"There are {stats['duplicates']:,} duplicate rows ({stats['duplicates']/stats['n_rows']*100:.1f}% of the dataset), "
            f"which may need deduplication before modeling."
        )

    # Correlations
    if stats["top_correlations"]:
        c1, c2, r = stats["top_correlations"][0]
        direction = "positively" if r > 0 else "negatively"
        strength = "strongly" if abs(r) > 0.7 else "moderately" if abs(r) > 0.4 else "weakly"
        lines.append(
            f"The strongest relationship in the data is between {c1} and {c2}, "
            f"which are {strength} {direction} correlated (r = {r})."
        )
        if len(stats["top_correlations"]) > 1:
            other_pairs = ", ".join(
                [f"{a} & {b} (r={rv})" for a, b, rv in stats["top_correlations"][1:4]]
            )
            lines.append(f"Other notable associations: {other_pairs}.")

    # Skewness
    if stats["skewed_cols"]:
        skewed_list = ", ".join(
            [f"{c} (skew={v})" for c, v in list(stats["skewed_cols"].items())[:4]]
        )
        lines.append(
            f"Several numeric columns exhibit significant skewness: {skewed_list}. "
            f"Log or power transformations may improve model performance."
        )

    # Outliers
    if stats["outlier_counts"]:
        out_list = ", ".join(
            [f"{c} ({n} points)" for c, n in list(stats["outlier_counts"].items())[:4]]
        )
        lines.append(
            f"Outliers were detected using the IQR method in: {out_list}. "
            f"These may represent genuine extremes or data entry errors — worth investigating."
        )

    # Categorical
    if stats["categorical_cols"]:
        cat_insights = []
        for col in stats["categorical_cols"][:3]:
            vc = df[col].value_counts()
            top_val = vc.index[0]
            top_pct = vc.iloc[0] / len(df) * 100
            cat_insights.append(f"{col} is dominated by '{top_val}' ({top_pct:.1f}%)")
        lines.append("Categorical patterns: " + "; ".join(cat_insights) + ".")

    # Closing
    lines.append(
        "\nOverall, this dataset "
        + (
            "appears well-suited for machine learning with minimal preprocessing required."
            if stats["missing_pct"] < 5 and len(stats["skewed_cols"]) < 3
            else "will benefit from some data cleaning and feature engineering before modeling."
        )
    )

    return "\n\n".join(lines)