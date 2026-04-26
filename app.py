import streamlit as st
import pandas as pd
import numpy as np
import pathlib
import warnings
warnings.filterwarnings("ignore")

from src.analysis import compute_eda_stats, generate_narrative
from src.visualizations import (
    plot_distributions,
    plot_correlation_heatmap,
    plot_missing_values,
    plot_categorical_bars,
    plot_outliers,
    plot_pairplot_sample,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataStory · AI-Powered EDA",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
css_path = pathlib.Path("assets/style.css")
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">DataStory</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload a CSV · Get an Analyst\'s Eye · Tell the Story Your Data Hides</div>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")
    sample_size = st.slider(
        "Max rows to analyze", 500, 50000, 10000, step=500,
        help="Large datasets are sampled for speed.",
    )
    corr_method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
    top_categories = st.slider("Top categories to show", 5, 20, 10)
    show_raw = st.checkbox("Show raw data table", value=False)
    st.markdown("---")
    st.markdown("**About**")
    st.markdown("DataStory runs fully local — no data leaves your machine.")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Drop your CSV here", type=["csv"], label_visibility="collapsed")

# Use sample if nothing uploaded
if uploaded is None:
    sample_path = pathlib.Path("data/sample.csv")
    use_sample = st.checkbox("Try with sample dataset (Iris)", value=False)
    if use_sample and sample_path.exists():
        uploaded = open(sample_path, "rb")
        uploaded.name = "sample.csv"

if uploaded is None:
    # Landing state
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Auto EDA</div>
            <div class="stat-value">📊</div>
            <p style="color:#666;font-size:0.85rem;margin-top:0.5rem">Shape, types, missing values, distributions</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Correlations</div>
            <div class="stat-value">🔗</div>
            <p style="color:#666;font-size:0.85rem;margin-top:0.5rem">Heatmaps, outliers, pair relationships</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Narrative</div>
            <div class="stat-value">✍️</div>
            <p style="color:#666;font-size:0.85rem;margin-top:0.5rem">Plain-English story of your dataset</p>
        </div>""", unsafe_allow_html=True)
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file, sample):
    df = pd.read_csv(file)
    if len(df) > sample:
        df = df.sample(sample, random_state=42).reset_index(drop=True)
    return df

with st.spinner("Reading your dataset..."):
    df = load_data(uploaded, sample_size)

stats = compute_eda_stats(df, corr_method)

# ── Overview cards ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    ("Rows",        f"{stats['n_rows']:,}"),
    ("Columns",     str(stats['n_cols'])),
    ("Numeric",     str(stats['n_numeric'])),
    ("Categorical", str(stats['n_categorical'])),
    ("Missing %",   f"{stats['missing_pct']:.1f}%"),
]
for col, (label, val) in zip([c1, c2, c3, c4, c5], cards):
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{val}</div>
        </div>""", unsafe_allow_html=True)

# ── Narrative ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">The Story</div>', unsafe_allow_html=True)
narrative = generate_narrative(df, stats, uploaded.name)
st.markdown(f'<div class="narrative-box">{narrative}</div>', unsafe_allow_html=True)

# Quick insight pills
st.markdown("")
insights = stats.get("quick_insights", [])
if insights:
    pills_html = "".join(f'<span class="insight-pill">💡 {i}</span>' for i in insights)
    st.markdown(pills_html, unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Deep Dive</div>', unsafe_allow_html=True)
tabs = st.tabs([
    "📐 Distributions",
    "🔗 Correlations",
    "🚨 Missing & Outliers",
    "🗂 Column Profiles",
    "🔀 Pair View",
])

with tabs[0]:
    figs = plot_distributions(df, stats)
    if figs:
        for fig in figs:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No numeric columns found for distribution plots.")

with tabs[1]:
    fig_corr = plot_correlation_heatmap(df, stats, corr_method)
    if fig_corr:
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Need at least 2 numeric columns for correlation analysis.")

    fig_cat = plot_categorical_bars(df, stats, top_categories)
    if fig_cat:
        st.plotly_chart(fig_cat, use_container_width=True)

with tabs[2]:
    fig_miss = plot_missing_values(df, stats)
    if fig_miss:
        st.plotly_chart(fig_miss, use_container_width=True)
    else:
        st.success("✅ No missing values in this dataset!")

    fig_out = plot_outliers(df, stats)
    if fig_out:
        st.plotly_chart(fig_out, use_container_width=True)

with tabs[3]:
    profile_df = stats["column_profiles"]
    st.dataframe(
        profile_df.style.format(
            precision=3,
            na_rep="—",
        ).background_gradient(
            subset=[c for c in ["missing_%", "unique_%"] if c in profile_df.columns],
            cmap="YlOrRd",
        ),
        use_container_width=True,
        height=400,
    )

with tabs[4]:
    fig_pair = plot_pairplot_sample(df, stats)
    if fig_pair:
        st.plotly_chart(fig_pair, use_container_width=True)
    else:
        st.info("Need at least 2 numeric columns for pair view.")

# ── Raw data ──────────────────────────────────────────────────────────────────
if show_raw:
    st.markdown('<div class="section-header">Raw Data</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=350)