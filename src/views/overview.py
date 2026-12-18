import plotly.express as px
import streamlit as st

from src.data import QUALITY_DF
from src.ui_helpers import style_fig


def render_overview(plotly_template: str) -> None:
    """Render Page 1: Overview & Data Quality."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Events", "109.95M", "Oct + Nov 2019")
    col2.metric("Buying Customers", "697,470", "1.51% purchase rate")
    col3.metric("Top Category", "Electronics", "$381.7M revenue")
    col4.metric("Best Clustering", "KMeans (k=3)", "Silhouette 0.3995")

    st.markdown("### Project Architecture")
    st.info(
        "Because `2019-Oct.csv` and `2019-Nov.csv` total ~15 GB on disk (~109.95M rows), "
        "the pipeline uses **DuckDB** for out-of-core SQL aggregation into 697,470 buyer-level "
        "RFM + behavioral records, followed by a **Scikit-Learn** pipeline "
        "(`log1p` -> `StandardScaler` -> `PCA(n_components=2)` -> `KMeans`)."
    )

    st.markdown("### Data Discovery & Quality Audit")
    q_col1, q_col2 = st.columns([1.2, 1])
    with q_col1:
        st.dataframe(QUALITY_DF, width="stretch", hide_index=True)
    with q_col2:
        fig_quality = px.bar(
            QUALITY_DF.iloc[1:].sort_values("Count", ascending=True),
            x="Count",
            y="Metric",
            orientation="h",
            text_auto=".2s",
            color="Count",
            color_continuous_scale="Blues",
            title="Row Volume & Data Quality Breakdown",
        )
        fig_quality.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_quality, plotly_template, height=320), width="stretch")
