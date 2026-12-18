import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import SEGMENT_CENTROIDS, SEGMENT_COLORS, SEGMENT_RECOMMENDATIONS
from src.model import classify_customer
from src.ui_helpers import style_fig


def render_simulator(plotly_template: str) -> None:
    """Render Page 4: Interactive Segment Simulator."""
    st.markdown("### Interactive Customer Segment Predictor")
    st.write("Adjust a customer's RFM and behavioral metrics to see which segment they align with:")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.slider("Recency (days since last purchase)", 0, 60, 14)
        frequency = st.slider("Frequency (purchase sessions)", 1, 30, 4)
    with col2:
        monetary = st.number_input("Monetary (Total Spend $)", min_value=1.0, max_value=50000.0, value=1500.0, step=50.0)
        total_views = st.slider("Total Product Views", 1, 500, 80)
    with col3:
        total_carts = st.slider("Total Add-to-Cart Events", 0, 100, 8)
        conv_rate = st.slider("Session Conversion Rate", 0.01, 1.00, 0.35, step=0.01)

    predicted_segment, distances = classify_customer(recency, frequency, monetary, total_views, total_carts, conv_rate)

    st.success(f"**Predicted Segment:** {predicted_segment}")
    st.info(f"**Recommended Action:** {SEGMENT_RECOMMENDATIONS[predicted_segment]}")

    dist_df = pd.DataFrame(
        {"Segment": list(distances.keys()), "Normalized Distance to Centroid": list(distances.values())}
    ).sort_values("Normalized Distance to Centroid")

    sim_c1, sim_c2 = st.columns(2)
    with sim_c1:
        sim_labels = ["Recency", "Frequency", "Monetary", "Views", "Carts", "Conv. Rate"]
        user_vec = np.array(
            [
                np.log1p(recency),
                np.log1p(frequency),
                np.log1p(monetary),
                np.log1p(total_views),
                np.log1p(total_carts),
                np.log1p(conv_rate),
            ]
        )
        max_vec = np.maximum(user_vec, np.max(list(SEGMENT_CENTROIDS.values()), axis=0))
        max_vec = np.where(max_vec == 0, 1.0, max_vec)

        fig_sim_radar = go.Figure()
        for seg_name, centroid in SEGMENT_CENTROIDS.items():
            c_norm = (centroid / max_vec).tolist()
            fig_sim_radar.add_trace(
                go.Scatterpolar(
                    r=c_norm + [c_norm[0]],
                    theta=sim_labels + [sim_labels[0]],
                    name=seg_name,
                    line=dict(color=SEGMENT_COLORS[seg_name], dash="dot"),
                    opacity=0.7,
                )
            )
        u_norm = (user_vec / max_vec).tolist()
        fig_sim_radar.add_trace(
            go.Scatterpolar(
                r=u_norm + [u_norm[0]],
                theta=sim_labels + [sim_labels[0]],
                fill="toself",
                name="Simulated Customer",
                line=dict(color="#EC4899", width=3),
                opacity=0.85,
            )
        )
        fig_sim_radar.update_layout(
            title="Simulated Customer vs. Segment Centroids (log1p Normalized)",
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        )
        st.plotly_chart(style_fig(fig_sim_radar, plotly_template, height=400), width="stretch")

    with sim_c2:
        fig_dist = px.bar(
            dist_df.sort_values("Normalized Distance to Centroid", ascending=False),
            x="Normalized Distance to Centroid",
            y="Segment",
            orientation="h",
            color="Segment",
            text_auto=".3f",
            color_discrete_map=SEGMENT_COLORS,
            title="Distance to Each Segment Centroid (Lower = Closer Match)",
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_dist, plotly_template, height=400), width="stretch")
