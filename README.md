# E-Commerce Customer Segmentation & Funnel Analytics (110M+ Events)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecommerce-behavior-segmentation.streamlit.app/)

**Live Deployment:** [ecommerce-behavior-segmentation.streamlit.app](https://ecommerce-behavior-segmentation.streamlit.app/)  
**Project Report (PDF):** [report/ecommerce-behavior-segmentation-report.pdf](report/ecommerce-behavior-segmentation-report.pdf)

---

## Author
- **Name:** Shubham Yadav
- **Education:** IIT Madras — BS in Data Science and Applications
- **LinkedIn:** [linkedin.com/in/shubham-yadav-402483345](https://www.linkedin.com/in/shubham-yadav-402483345)

---

## About This Project
This project processes **109,950,743** e-commerce clickstream events (~14.68 GB across `2019-Oct.csv` and `2019-Nov.csv`) out-of-core using **DuckDB**, performs funnel and anomaly analysis, engineers **RFM + Behavioral features** for **697,470 buying customers**, and applies **Unsupervised Machine Learning** (`log1p` → `StandardScaler` → `PCA` → `KMeans`) to segment customers into actionable groups:

- **VIP Loyalists** (19.9% of buyers, \$2,255.20 avg spend, 5.00 avg purchase frequency)
- **Window-Shoppers** (48.4% of buyers, 70.59 avg views, 15.11% session conversion)
- **Direct / High-Intent** (31.7% of buyers, 69.80% session conversion, 7.42 avg views)

The interactive **Streamlit + Plotly** web application includes a **Light/Dark mode toggle**, card-style sidebar navigation, interactive Plotly visualizations (conversion funnel, category revenue/purchases/AOV switcher, dual-axis mid-November anomaly chart, normalized segment profile radar, browsing vs. conversion bubble chart), a 5-model clustering comparison, a live **Segment Simulator**, and an **Analyze Your Dataset** page (supporting CSV uploads with `,`/`;`/`\t`/`|`/`:` delimiter auto-detection, **Auto-Select Columns**, flexible 2–6 feature scoring, 6 interactive business-insight charts, and formula-safe CSV & Markdown report downloads).

### Model Comparison & Silhouette Scores (20,000-Customer Sample)
| Model | Clusters Found | Silhouette Score |
| --- | :---: | :---: |
| **KMeans (`k=3`)** *(selected)* | 3 | **0.3990** *(0.3995 in grid search)* |
| MiniBatchKMeans (`k=3`) | 3 | 0.3989 |
| GaussianMixture (`k=3`) | 3 | 0.3988 |
| Agglomerative (`k=3`) | 3 | 0.3450 |
| DBSCAN (`eps=0.5`) | 1 | N/A |

---

## Dataset & Attribution
- **Kaggle Dataset:** [eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) by Michael Kechinov
- **Original Source:** [REES46 Marketing Platform](https://rees46.com/) ([Open CDP](https://rees46.com/en/open-cdp))
- **Files Used:** `2019-Oct.csv` (42,448,764 rows) & `2019-Nov.csv` (67,501,979 rows) — 9 columns (`event_time`, `event_type`, `product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id`, `user_session`)

---

## File Structure
```text
ecommerce-behavior-segmentation/
├── .streamlit/
│   └── config.toml                        # Default Light Mode theme configuration
├── assets/                                # Extracted EDA & ML visualizations from notebook
│   ├── eda_daily_trend.png
│   ├── model_comparison_metrics.png
│   ├── model_comparison_scatter.png
│   ├── pca_clusters.png
│   ├── rfm_distributions.png
│   ├── segment_profiles.png
│   └── top_brands_hourly.png
├── notebook/
│   ├── .gitkeep
│   ├── ecommerce-behavior-2026.ipynb      # Main DuckDB + Scikit-Learn analysis notebook
│   └── ecommerce-behavior-2026 (1).ipynb  # Earlier draft notebook
├── report/
│   ├── .gitkeep
│   └── ecommerce-behavior-segmentation-report.pdf  # Full analytical PDF report with charts
├── app.py                                 # Entry point, header, sidebar navigation & error boundary
├── src/
│   ├── data.py                            # Pre-computed datasets, centroids, feature specs & colors
│   ├── model.py                           # Single & batch customer classification (log1p Euclidean)
│   ├── ui_helpers.py                      # Plotly theming, Light/Dark CSS & segment guide cards
│   └── views/
│       ├── overview.py                    # Overview & Data Quality page
│       ├── funnel_eda.py                  # Funnel & EDA Insights page
│       ├── segments_ml.py                 # Customer Segments & ML page
│       ├── simulator.py                   # Interactive Segment Simulator page
│       ├── analyze_dataset.py             # Custom CSV upload, auto-mapping, charts & downloads
│       └── recommendations.py             # Business Recommendations page
├── requirements.txt                       # Python dependencies (Streamlit >= 1.50.0)
└── README.md                              # Project documentation
```

---

## How to Run Locally
1. **Clone the repository:**
   ```bash
   git clone https://github.com/24f1002802/ecommerce-behavior-segmentation.git
   cd ecommerce-behavior-segmentation
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## How to Deploy on Streamlit Community Cloud
1. Push your code to the `main` branch on GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** → **Yup, I have an app**.
4. Choose:
   - **Repository:** `24f1002802/ecommerce-behavior-segmentation`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy** (pre-aggregated metrics and `assets/` are included in the repo, so no 14.68 GB CSV download is required).
