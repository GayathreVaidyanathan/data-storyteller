import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# ── Theme ─────────────────────────────────────────────────────────────────────
CARD_BG = "#18181c"
GRID_COLOR = "#2a2a30"
TEXT_COLOR = "#e8e4dc"
PALETTE = ["#f5c842", "#f09a28", "#e8704a", "#6ec6f5", "#a78bfa", "#34d399", "#f87171", "#60a5fa"]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(family="DM Sans, sans-serif", color=TEXT_COLOR, size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
)


def _apply_theme(fig, title="", height=400):
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text=title, font=dict(size=16, color=TEXT_COLOR)),
        height=height,
    )
    return fig


# ── Distributions ─────────────────────────────────────────────────────────────
def plot_distributions(df: pd.DataFrame, stats: dict):
    numeric_cols = stats["numeric_cols"]
    if not numeric_cols:
        return []

    cols_per_row = 3
    rows = (len(numeric_cols) + cols_per_row - 1) // cols_per_row

    fig = make_subplots(
        rows=rows,
        cols=cols_per_row,
        subplot_titles=numeric_cols,
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    for idx, col in enumerate(numeric_cols):
        r = idx // cols_per_row + 1
        c = idx % cols_per_row + 1
        series = df[col].dropna()

        fig.add_trace(
            go.Histogram(
                x=series,
                name=col,
                marker_color=PALETTE[idx % len(PALETTE)],
                opacity=0.85,
                showlegend=False,
                nbinsx=30,
            ),
            row=r,
            col=c,
        )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="Numeric Distributions", font=dict(size=16, color=TEXT_COLOR)),
        height=300 * rows,
    )
    return [fig]


# ── Correlation heatmap ───────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, stats: dict, method: str):
    corr = stats["corr_matrix"]
    if corr is None or corr.shape[0] < 2:
        return None

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    corr_masked = corr.copy().astype(float)
    corr_masked[mask] = np.nan

    fig = go.Figure(go.Heatmap(
        z=corr_masked.values,
        x=corr_masked.columns.tolist(),
        y=corr_masked.index.tolist(),
        colorscale=[
            [0.0, "#e8704a"],
            [0.5, CARD_BG],
            [1.0, "#f5c842"],
        ],
        zmid=0,
        zmin=-1,
        zmax=1,
        text=corr_masked.round(2).values,
        texttemplate="%{text}",
        hoverongaps=False,
        colorbar=dict(
            tickcolor=TEXT_COLOR,
            tickfont=dict(color=TEXT_COLOR),
            outlinecolor=GRID_COLOR,
        ),
    ))

    _apply_theme(fig, title=f"Correlation Matrix ({method.title()})", height=max(350, len(corr.columns) * 45))
    return fig


# ── Categorical bar charts ────────────────────────────────────────────────────
def plot_categorical_bars(df: pd.DataFrame, stats: dict, top_n: int = 10):
    cat_cols = stats["categorical_cols"]
    if not cat_cols:
        return None

    cols_to_show = cat_cols[:6]
    rows = (len(cols_to_show) + 1) // 2

    fig = make_subplots(
        rows=rows,
        cols=2,
        subplot_titles=cols_to_show,
        vertical_spacing=0.14,
        horizontal_spacing=0.12,
    )

    for idx, col in enumerate(cols_to_show):
        r = idx // 2 + 1
        c = idx % 2 + 1
        vc = df[col].value_counts().head(top_n)

        fig.add_trace(
            go.Bar(
                x=vc.values,
                y=vc.index.astype(str),
                orientation="h",
                name=col,
                marker_color=PALETTE[idx % len(PALETTE)],
                showlegend=False,
                opacity=0.85,
            ),
            row=r,
            col=c,
        )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="Categorical Value Distributions", font=dict(size=16, color=TEXT_COLOR)),
        height=300 * rows,
    )
    return fig


# ── Missing values ────────────────────────────────────────────────────────────
def plot_missing_values(df: pd.DataFrame, stats: dict):
    miss = stats["missing_per_col"]
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        return None

    fig = go.Figure(go.Bar(
        x=miss.values,
        y=miss.index.tolist(),
        orientation="h",
        marker=dict(
            color=miss.values,
            colorscale=[[0, "#f09a28"], [1, "#e8704a"]],
        ),
        text=[f"{v:.1f}%" for v in miss.values],
        textposition="outside",
    ))

    _apply_theme(fig, title="Missing Values by Column (%)", height=max(300, len(miss) * 40))
    fig.update_layout(xaxis=dict(title="Missing %", gridcolor=GRID_COLOR, range=[0, miss.max() * 1.25]))
    return fig


# ── Outliers (box plots) ──────────────────────────────────────────────────────
def plot_outliers(df: pd.DataFrame, stats: dict):
    outlier_cols = list(stats["outlier_counts"].keys())
    if not outlier_cols:
        outlier_cols = stats["numeric_cols"][:8]
    if not outlier_cols:
        return None

    outlier_cols = outlier_cols[:8]
    fig = go.Figure()

    for idx, col in enumerate(outlier_cols):
        fig.add_trace(go.Box(
            y=df[col].dropna(),
            name=col,
            marker_color=PALETTE[idx % len(PALETTE)],
            line_color=PALETTE[idx % len(PALETTE)],
            boxpoints="outliers",
            jitter=0.3,
        ))

    _apply_theme(fig, title="Outlier Detection (IQR Method)", height=400)
    fig.update_layout(showlegend=False)
    return fig


# ── Pair plot ─────────────────────────────────────────────────────────────────
def plot_pairplot_sample(df: pd.DataFrame, stats: dict):
    numeric_cols = stats["numeric_cols"]
    if len(numeric_cols) < 2:
        return None

    cols = numeric_cols[:5]
    sample = df[cols].dropna().sample(min(300, len(df)), random_state=42)

    color_col = None
    if stats["categorical_cols"]:
        cc = stats["categorical_cols"][0]
        if df[cc].nunique() <= 10:
            color_col = cc
            sample = sample.copy()
            sample[cc] = df.loc[sample.index, cc]

    fig = px.scatter_matrix(
        sample,
        dimensions=cols,
        color=color_col,
        color_discrete_sequence=PALETTE,
        opacity=0.6,
    )

    fig.update_traces(
        diagonal_visible=False,
        marker=dict(size=3),
        showupperhalf=False,
    )

    _apply_theme(fig, title="Pair Plot (sampled)", height=600)
    return fig