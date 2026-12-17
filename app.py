import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="E-Commerce Customer Segmentation & Funnel Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Pre-computed datasets from notebook/ecommerce-behavior-2026.ipynb (110M+ rows)
# ---------------------------------------------------------------------------
FUNNEL_DF = pd.DataFrame(
    {
        "Stage": ["View", "Cart", "Purchase"],
        "Events": [104_335_509, 3_955_446, 1_659_788],
        "Share (%)": [94.89, 3.60, 1.51],
        "Unique Users": [5_316_128, 1_054_133, 697_470],
    }
)

NOV_ANOMALY_DF = pd.DataFrame(
    {
        "Date": ["2019-11-14", "2019-11-15", "2019-11-16", "2019-11-17", "2019-11-18"],
        "Day": ["Thursday", "Friday", "Saturday", "Sunday", "Monday"],
        "Purchases": [22_124, 0, 68_247, 185_195, 28_537],
        "Revenue ($)": [6_949_925.13, 0.0, 23_442_969.87, 57_774_481.92, 8_251_007.90],
    }
)

CATEGORIES_DF = pd.DataFrame(
    {
        "Category": [
            "electronics",
            "unknown",
            "appliances",
            "computers",
            "furniture",
            "auto",
            "construction",
            "apparel",
            "kids",
            "sport",
        ],
        "Purchases": [916_667, 407_643, 174_022, 62_332, 19_843, 21_339, 16_500, 22_217, 11_648, 2_725],
        "Revenue ($)": [
            381_714_300.0,
            52_805_440.0,
            32_223_620.0,
            25_373_210.0,
            4_216_980.0,
            2_649_036.0,
            2_013_386.0,
            1_805_963.0,
            1_401_904.0,
            718_251.8,
        ],
    }
)

SEGMENTS_DF = pd.DataFrame(
    {
        "Segment": ["VIP Loyalists", "Window-Shoppers", "Direct / High-Intent"],
        "Customers": [138_821, 337_342, 221_307],
        "Share (%)": [19.9, 48.4, 31.7],
        "Recency (days)": [13.28, 26.61, 28.48],
        "Frequency": [5.00, 1.25, 1.29],
        "Avg Spend ($)": [2255.20, 268.25, 459.05],
        "Avg Views": [103.80, 70.59, 7.42],
        "Avg Carts": [10.58, 2.90, 1.43],
        "Session Conversion (%)": [35.71, 15.11, 69.80],
    }
)

MODEL_COMP_DF = pd.DataFrame(
    {
        "Model": [
            "KMeans (k=3)",
            "MiniBatchKMeans (k=3)",
            "GaussianMixture (k=3)",
            "Agglomerative (k=3)",
            "DBSCAN (eps=0.5)",
        ],
        "Clusters Found": [3, 3, 3, 3, 1],
        "Silhouette Score": [0.3990, 0.3989, 0.3988, 0.3450, None],
    }
)

QUALITY_DF = pd.DataFrame(
    {
        "Metric": [
            "Total Combined Rows",
            "2019-Oct.csv Rows",
            "2019-Nov.csv Rows",
            "Null category_code",
            "Null brand",
            "Null user_session",
            "Zero or Negative price",
        ],
        "Count": [109_950_743, 42_448_764, 67_501_979, 35_413_780, 15_331_243, 12, 256_761],
        "Notes": [
            "9 columns (DuckDB out-of-core SQL)",
            "October 2019 clickstream",
            "November 2019 clickstream",
            "Preserved as 'unknown' (32.2%)",
            "Preserved as 'unknown' (13.9%)",
            "Filtered out during feature engineering",
            "Filtered out (~0.23%)",
        ],
    }
)

# Log-transformed feature centroids for interactive customer segment prediction
SEGMENT_CENTROIDS = {
    "VIP Loyalists": np.array([np.log1p(13.28), np.log1p(5.00), np.log1p(2255.20), np.log1p(103.80), np.log1p(10.58), np.log1p(0.3571)]),
    "Window-Shoppers": np.array([np.log1p(26.61), np.log1p(1.25), np.log1p(268.25), np.log1p(70.59), np.log1p(2.90), np.log1p(0.1511)]),
    "Direct / High-Intent": np.array([np.log1p(28.48), np.log1p(1.29), np.log1p(459.05), np.log1p(7.42), np.log1p(1.43), np.log1p(0.6980)]),
}

SEGMENT_RECOMMENDATIONS = {
    "VIP Loyalists": "Provide early access to Apple & Samsung launches, priority support, and tiered loyalty perks to protect top revenue.",
    "Window-Shoppers": "Trigger automated cart-reminder emails and time-limited discounts during peak hours (08:00–10:00 UTC) to lift the 15.1% conversion rate.",
    "Direct / High-Intent": "Send targeted cross-sell and replenishment campaigns to bring these decisive buyers back sooner (current avg recency: 28.5 days).",
}


SEGMENT_COLORS = {
    "VIP Loyalists": "#10B981",
    "Window-Shoppers": "#F59E0B",
    "Direct / High-Intent": "#3B82F6",
}


def style_fig(fig: go.Figure, template: str, height: int | None = None) -> go.Figure:
    """Apply consistent theme, transparent background, and margins to Plotly figures."""
    layout_kwargs = dict(
        template=template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    return fig


def show_asset(filename: str, caption: str) -> None:
    """Display an extracted notebook chart if available."""
    path = os.path.join("assets", filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)


def classify_customer(recency: float, freq: float, monetary: float, views: float, carts: float, conv: float) -> tuple[str, dict[str, float]]:
    """Classify a customer profile using Euclidean distance in log1p space to segment centroids."""
    vec = np.array([
        np.log1p(recency),
        np.log1p(freq),
        np.log1p(monetary),
        np.log1p(views),
        np.log1p(carts),
        np.log1p(conv),
    ])
    # Approximate feature scales across log1p RFM features
    scales = np.array([0.8, 0.5, 1.2, 1.4, 0.9, 0.2])
    distances = {
        name: float(np.linalg.norm((vec - centroid) / scales))
        for name, centroid in SEGMENT_CENTROIDS.items()
    }
    best = min(distances, key=distances.get)
    return best, distances


# ---------------------------------------------------------------------------
# Sidebar Navigation & Theme Switcher
# ---------------------------------------------------------------------------
st.sidebar.title("Navigation")
dark_mode = st.sidebar.toggle("Dark Mode", value=False)
plotly_template = "plotly_dark" if dark_mode else "plotly_white"

if dark_mode:
    st.markdown(
        """
        <style>
        .stApp { background-color: #0F172A; color: #F8FAFC; }
        section[data-testid="stSidebar"] { background-color: #1E293B; color: #F8FAFC; }
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #F8FAFC; }
        .stMarkdown, .stCaption, h1, h2, h3, p, label { color: #F8FAFC !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .stApp { background-color: #FFFFFF; color: #0F172A; }
        section[data-testid="stSidebar"] { background-color: #F1F5F9; color: #0F172A; }
        </style>
        """,
        unsafe_allow_html=True,
    )

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview & Data Quality",
        "Funnel & EDA Insights",
        "Customer Segments & ML",
        "Segment Simulator",
        "Business Recommendations",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Dataset:** [REES46 Multi-Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)  \n"
    "**Source:** [REES46 Open CDP](https://rees46.com/en/open-cdp)  \n"
    "**Volume:** 109,950,743 Events (14.68 GB)  \n"
    "**Buyers Segmented:** 697,470  \n"
    "**Engine:** DuckDB + Scikit-Learn"
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("E-Commerce Customer Segmentation & Funnel Analytics")
st.caption("Out-of-core analytics & unsupervised ML on 110M+ clickstream events (Oct–Nov 2019)")

# ---------------------------------------------------------------------------
# Page 1: Overview & Data Quality
# ---------------------------------------------------------------------------
if page == "Overview & Data Quality":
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
        st.dataframe(QUALITY_DF, use_container_width=True, hide_index=True)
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
        st.plotly_chart(style_fig(fig_quality, plotly_template, height=320), use_container_width=True)

# ---------------------------------------------------------------------------
# Page 2: Funnel & EDA Insights
# ---------------------------------------------------------------------------
elif page == "Funnel & EDA Insights":
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Conversion Funnel (109.95M Events)")
        fig_funnel = px.funnel(
            FUNNEL_DF,
            x="Events",
            y="Stage",
            text="Share (%)",
            hover_data={"Unique Users": ":,"},
            color="Stage",
            color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981"],
        )
        fig_funnel.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_funnel, plotly_template, height=390), use_container_width=True)

    with c2:
        st.markdown("### Top 10 Categories")
        cat_metric = st.radio(
            "Category Metric",
            ["Revenue ($)", "Purchases", "Avg Order Value ($)"],
            horizontal=True,
            label_visibility="collapsed",
        )
        cat_df = CATEGORIES_DF.copy()
        cat_df["Avg Order Value ($)"] = (cat_df["Revenue ($)"] / cat_df["Purchases"]).round(2)
        text_fmt = "$.2s" if cat_metric == "Revenue ($)" else ("$.2f" if cat_metric == "Avg Order Value ($)" else ".2s")
        fig_cat = px.bar(
            cat_df.sort_values(cat_metric, ascending=True),
            x=cat_metric,
            y="Category",
            orientation="h",
            text_auto=text_fmt,
            hover_data={"Purchases": ":,", "Revenue ($)": ":,.0f"},
            color=cat_metric,
            color_continuous_scale="Blues",
        )
        fig_cat.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_cat, plotly_template, height=350), use_container_width=True)

    st.markdown("### Mid-November Anomaly Investigation (Nov 14 – Nov 18)")
    fig_anom = make_subplots(specs=[[{"secondary_y": True}]])
    fig_anom.add_trace(
        go.Bar(
            x=NOV_ANOMALY_DF["Date"],
            y=NOV_ANOMALY_DF["Revenue ($)"],
            name="Revenue ($)",
            marker_color=["#64748B", "#EF4444", "#3B82F6", "#10B981", "#64748B"],
            hovertemplate="%{x}<br>Revenue: $%{y:,.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_anom.add_trace(
        go.Scatter(
            x=NOV_ANOMALY_DF["Date"],
            y=NOV_ANOMALY_DF["Purchases"],
            name="Purchases",
            mode="lines+markers+text",
            text=[f"{p:,}" for p in NOV_ANOMALY_DF["Purchases"]],
            textposition="top center",
            line=dict(color="#F59E0B", width=3),
            marker=dict(size=9),
            hovertemplate="%{x}<br>Purchases: %{y:,}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_anom.add_annotation(
        x="2019-11-15",
        y=0,
        text="Logging Outage ($0)",
        showarrow=True,
        arrowhead=2,
        ay=-45,
        font=dict(color="#EF4444", size=12),
    )
    fig_anom.update_layout(
        title="Logging Outage on Nov 15 Followed by Weekend Surge (Nov 16–17)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_anom.update_yaxes(title_text="Revenue ($)", secondary_y=False)
    fig_anom.update_yaxes(title_text="Purchases", secondary_y=True)
    st.plotly_chart(style_fig(fig_anom, plotly_template, height=380), use_container_width=True)

    with st.expander("View Original Notebook EDA Charts (Daily Trend, Top Brands & Peak Hours)"):
        show_asset("eda_daily_trend.png", "Daily Clickstream & Revenue Trend")
        show_asset("top_brands_hourly.png", "Top Revenue Brands (Apple, Samsung, Xiaomi) & Peak Shopping Hours (UTC)")

# ---------------------------------------------------------------------------
# Page 3: Customer Segments & ML
# ---------------------------------------------------------------------------
elif page == "Customer Segments & ML":
    st.markdown("### Customer Segment Profiles (697,470 Buyers)")
    st.dataframe(SEGMENTS_DF, use_container_width=True, hide_index=True)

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
        st.plotly_chart(style_fig(fig_seg_size, plotly_template, height=380), use_container_width=True)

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
        st.plotly_chart(style_fig(fig_seg_metric, plotly_template, height=330), use_container_width=True)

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
        st.plotly_chart(style_fig(fig_radar, plotly_template, height=420), use_container_width=True)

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
        st.plotly_chart(style_fig(fig_bubble, plotly_template, height=420), use_container_width=True)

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
    st.plotly_chart(style_fig(fig_models, plotly_template, height=360), use_container_width=True)

    with st.expander("View Original Notebook ML & PCA Charts"):
        show_asset("rfm_distributions.png", "RFM Feature Distributions (Log-Normal Monetary)")
        show_asset("segment_profiles.png", "Cluster Profiles")
        show_asset("pca_clusters.png", "2D PCA Cluster Projection")
        show_asset("model_comparison_scatter.png", "Multi-Model Cluster Boundaries (20k Sample)")

# ---------------------------------------------------------------------------
# Page 4: Interactive Segment Simulator
# ---------------------------------------------------------------------------
elif page == "Segment Simulator":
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
        user_vec = np.array([
            np.log1p(recency),
            np.log1p(frequency),
            np.log1p(monetary),
            np.log1p(total_views),
            np.log1p(total_carts),
            np.log1p(conv_rate),
        ])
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
        st.plotly_chart(style_fig(fig_sim_radar, plotly_template, height=400), use_container_width=True)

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
        st.plotly_chart(style_fig(fig_dist, plotly_template, height=400), use_container_width=True)

# ---------------------------------------------------------------------------
# Page 5: Business Recommendations
# ---------------------------------------------------------------------------
elif page == "Business Recommendations":
    st.markdown("### Actionable Business Playbook")
    st.markdown(
        """
1. **VIP Retention (`VIP Loyalists` — 138.8k customers, $2,255 avg spend):**  
   Protect this top revenue-generating segment with early access to **Apple & Samsung** launches, priority support, and tiered loyalty perks.
2. **Convert High-Browse Shoppers (`Window-Shoppers` — 337.3k customers, 70.6 avg views):**  
   Trigger automated cart-reminder emails and time-limited discounts between **`08:00–10:00 UTC`** (peak buying hours) to lift their **15.1%** conversion rate.
3. **Re-engage High-Intent Buyers (`Direct / High-Intent` — 221.3k customers, 69.8% conversion):**  
   These users know what they want and convert fast (`7.4` views) but have higher recency (`28.5` days). Send targeted cross-sell and replenishment campaigns to bring them back sooner.
4. **Fix Data Pipeline Monitoring:**  
   Add automated alerting for zero-event days like **`2019-11-15`** so tracking outages do not distort downstream analytics.
        """
    )
