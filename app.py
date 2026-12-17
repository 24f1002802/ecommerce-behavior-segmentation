import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    st.dataframe(QUALITY_DF, use_container_width=True, hide_index=True)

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
            color="Stage",
            color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981"],
        )
        fig_funnel.update_layout(showlegend=False, height=380, template=plotly_template)
        st.plotly_chart(fig_funnel, use_container_width=True)

    with c2:
        st.markdown("### Top 10 Categories by Revenue")
        fig_cat = px.bar(
            CATEGORIES_DF.sort_values("Revenue ($)", ascending=True),
            x="Revenue ($)",
            y="Category",
            orientation="h",
            text_auto=".2s",
            color="Revenue ($)",
            color_continuous_scale="Blues",
        )
        fig_cat.update_layout(coloraxis_showscale=False, height=380, template=plotly_template)
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("### Mid-November Anomaly Investigation (Nov 14 – Nov 18)")
    fig_anom = go.Figure()
    fig_anom.add_trace(
        go.Bar(
            x=NOV_ANOMALY_DF["Date"],
            y=NOV_ANOMALY_DF["Revenue ($)"],
            name="Revenue ($)",
            marker_color=["#64748B", "#EF4444", "#3B82F6", "#10B981", "#64748B"],
        )
    )
    fig_anom.update_layout(
        title="Logging Outage on Nov 15 Followed by Weekend Surge (Nov 16–17)",
        yaxis_title="Revenue ($)",
        height=350,
        template=plotly_template,
    )
    st.plotly_chart(fig_anom, use_container_width=True)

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
            color_discrete_sequence=["#10B981", "#F59E0B", "#3B82F6"],
        )
        fig_seg_size.update_layout(template=plotly_template)
        st.plotly_chart(fig_seg_size, use_container_width=True)

    with c2:
        fig_seg_spend = px.bar(
            SEGMENTS_DF,
            x="Segment",
            y="Avg Spend ($)",
            color="Segment",
            text_auto="$.2f",
            title="Average Spend ($) vs Segment",
            color_discrete_sequence=["#10B981", "#F59E0B", "#3B82F6"],
        )
        fig_seg_spend.update_layout(showlegend=False, template=plotly_template)
        st.plotly_chart(fig_seg_spend, use_container_width=True)

    st.markdown("### Multi-Model Comparison (20,000-Customer Sample)")
    fig_models = px.bar(
        MODEL_COMP_DF.dropna(),
        x="Model",
        y="Silhouette Score",
        color="Silhouette Score",
        text_auto=".4f",
        color_continuous_scale="Teal",
        title="Clustering Silhouette Score (Higher = Better)",
    )
    fig_models.update_layout(coloraxis_showscale=False, yaxis_range=[0, 0.5], template=plotly_template)
    st.plotly_chart(fig_models, use_container_width=True)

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
    st.dataframe(dist_df, use_container_width=True, hide_index=True)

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
