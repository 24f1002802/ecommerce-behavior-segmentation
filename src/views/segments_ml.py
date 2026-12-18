import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import MODEL_COMP_DF, SEGMENTS_DF, SEGMENT_COLORS
from src.ui_helpers import render_segment_guide, show_asset, style_fig


def render_segments_ml(plotly_template: str) -> None:
    """Render Page 3: Customer Segments & ML."""
    st.markdown("### Customer Segment Profiles (697,470 Buyers)")
    st.dataframe(SEGMENTS_DF, width="stretch", hide_index=True)
    render_segment_guide()

    c1, c2 = st.columns(2)
    with c1:
        fig_seg_size = px.pie(
            SEGMENTS_DF,
            names="Segment",
            values="Customers",
            title="Customer Share by Segment",
            hole=0.45,
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg_size.update_traces(textinfo="percent+label")
        st.plotly_chart(style_fig(fig_seg_size, plotly_template, height=380), width="stretch")

    with c2:
        seg_metric = st.selectbox(
            "Compare Segment Metric",
            ["Avg Spend ($)", "Session Conversion (%)", "Avg Views", "Avg Carts", "Frequency", "Recency (days)"],
        )
        fmt_map = {
            "Avg Spend ($)": "$.2f",
            "Session Conversion (%)": ".2f",
            "Avg Views": ".1f",
            "Avg Carts": ".2f",
            "Frequency": ".2f",
            "Recency (days)": ".1f",
        }
        fig_seg_metric = px.bar(
            SEGMENTS_DF,
            x="Segment",
            y=seg_metric,
            color="Segment",
            text_auto=fmt_map[seg_metric],
            title=f"{seg_metric} by Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg_metric.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_seg_metric, plotly_template, height=330), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        radar_cols = ["Recency (days)", "Frequency", "Avg Spend ($)", "Avg Views", "Avg Carts", "Session Conversion (%)"]
        fig_radar = go.Figure()
        for _, row in SEGMENTS_DF.iterrows():
            norm_vals = [float(row[col] / SEGMENTS_DF[col].max()) for col in radar_cols]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm_vals + [norm_vals[0]],
                    theta=radar_cols + [radar_cols[0]],
                    fill="toself",
                    name=row["Segment"],
                    line_color=SEGMENT_COLORS[row["Segment"]],
                    opacity=0.65,
                )
            )
        fig_radar.update_layout(
            title="Normalized Segment Profile Radar (Relative to Max)",
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        )
        st.plotly_chart(style_fig(fig_radar, plotly_template, height=420), width="stretch")

    with c4:
        fig_bubble = px.scatter(
            SEGMENTS_DF,
            x="Avg Views",
            y="Session Conversion (%)",
            size="Customers",
            color="Segment",
            text="Segment",
            size_max=65,
            hover_data={"Avg Spend ($)": ":$.2f", "Frequency": ":.2f", "Customers": ":,"},
            color_discrete_map=SEGMENT_COLORS,
            title="Browsing vs. Conversion Rate (Bubble Size = Customers)",
        )
        fig_bubble.update_traces(textposition="top center")
        fig_bubble.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_bubble, plotly_template, height=420), width="stretch")

    st.markdown("### Multi-Model Comparison (20,000-Customer Sample)")
    fig_models = px.bar(
        MODEL_COMP_DF.dropna(),
        x="Model",
        y="Silhouette Score",
        color="Silhouette Score",
        text_auto=".4f",
        hover_data=["Clusters Found"],
        color_continuous_scale="Teal",
        title="Clustering Silhouette Score (Higher = Better)",
    )
    fig_models.update_layout(coloraxis_showscale=False, yaxis_range=[0, 0.5])
    st.plotly_chart(style_fig(fig_models, plotly_template, height=340), width="stretch")

    with st.expander("View Original Notebook ML Visualizations (PCA, Elbow & Model Boundaries)"):
        show_asset("rfm_distributions.png", "RFM Feature Distributions (Log-Normal Monetary)")
        show_asset("segment_profiles.png", "Cluster Profiles")
        show_asset("pca_clusters.png", "2D PCA Cluster Projection")
        show_asset("model_comparison_scatter.png", "Multi-Model Cluster Boundaries (20k Sample)")
