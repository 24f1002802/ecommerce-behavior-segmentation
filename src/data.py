import numpy as np
import pandas as pd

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

# Log-transformed feature centroids for customer segment prediction
SEGMENT_CENTROIDS = {
    "VIP Loyalists": np.array(
        [np.log1p(13.28), np.log1p(5.00), np.log1p(2255.20), np.log1p(103.80), np.log1p(10.58), np.log1p(0.3571)]
    ),
    "Window-Shoppers": np.array(
        [np.log1p(26.61), np.log1p(1.25), np.log1p(268.25), np.log1p(70.59), np.log1p(2.90), np.log1p(0.1511)]
    ),
    "Direct / High-Intent": np.array(
        [np.log1p(28.48), np.log1p(1.29), np.log1p(459.05), np.log1p(7.42), np.log1p(1.43), np.log1p(0.6980)]
    ),
}

SEGMENT_RECOMMENDATIONS = {
    "VIP Loyalists": "Provide early access to Apple & Samsung launches, priority support, and tiered loyalty perks to protect top revenue.",
    "Window-Shoppers": "Trigger automated cart-reminder emails and time-limited discounts during peak hours (08:00–10:00 UTC) to lift the 15.1% conversion rate.",
    "Direct / High-Intent": "Send targeted cross-sell and replenishment campaigns to bring these decisive buyers back sooner (current avg recency: 28.5 days).",
}

SEGMENT_DESCRIPTIONS = {
    "VIP Loyalists": (
        "Repeat, high-spending customers who buy frequently (avg 5.0 purchases, $2,255 spend) "
        "and visited recently (avg 13.3 days). They are your most valuable core revenue drivers."
    ),
    "Window-Shoppers": (
        "Price-sensitive or hesitant browsers who view many products (avg 70.6 views) and add items to cart "
        "but rarely complete checkout (15.1% conversion, $268 avg spend). High potential if nudged with offers."
    ),
    "Direct / High-Intent": (
        "Fast, decisive buyers who know what they want—very few views (avg 7.4) with a high conversion rate (69.8%), "
        "though they buy less often (avg 28.5 days recency)."
    ),
}

SEGMENT_COLORS = {
    "VIP Loyalists": "#10B981",
    "Window-Shoppers": "#F59E0B",
    "Direct / High-Intent": "#3B82F6",
}

FEATURE_SPECS = [
    ("recency", "Recency (days)", 0.8, ["recency", "recency_days", "days_since_last_purchase"]),
    (
        "frequency",
        "Frequency (purchases)",
        0.5,
        ["frequency", "freq", "purchases", "orders", "purchase_sessions", "total_purchases", "numwebpurchases"],
    ),
    (
        "monetary",
        "Monetary (Total Spend $)",
        1.2,
        ["monetary", "spend", "total_spend", "revenue", "amount", "avg_spend", "mntwines"],
    ),
    (
        "total_views",
        "Total Views",
        1.4,
        ["total_views", "views", "view_count", "product_views", "numwebvisitsmonth"],
    ),
    ("total_carts", "Total Carts", 0.9, ["total_carts", "carts", "cart_count", "add_to_cart"]),
    ("conv_rate", "Conversion Rate (0–1)", 0.2, ["conv_rate", "conversion_rate", "session_conversion", "conversion"]),
]
FEATURE_SCALES = np.array([spec[2] for spec in FEATURE_SPECS])
