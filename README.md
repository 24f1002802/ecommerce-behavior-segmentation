# E-Commerce Customer Segmentation & Funnel Analytics (110M+ Events)

Interactive Streamlit dashboard and DuckDB + Scikit-Learn pipeline analyzing **109,950,743** e-commerce clickstream events (`2019-Oct.csv` & `2019-Nov.csv`) and segmenting **697,470** buying customers.

## Dataset Attribution
- **Kaggle Dataset:** [eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) by Michael Kechinov
- **Data Source:** [REES46 Marketing Platform](https://rees46.com/) ([Open CDP](https://rees46.com/en/open-cdp))
- **Files Used:** `2019-Oct.csv` (42,448,764 rows) & `2019-Nov.csv` (67,501,979 rows) — 14.68 GB combined

## Project Structure
- `app.py` — Streamlit dashboard (Funnel & EDA, Customer Segments, Model Comparison, Interactive Segment Simulator, Business Recommendations)
- `notebook/ecommerce-behavior-2026.ipynb` — Full DuckDB SQL & Scikit-Learn clustering notebook
- `assets/` — Extracted notebook visualizations
- `requirements.txt` — Python dependencies for Streamlit deployment

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and select this repository (`main` branch, `app.py`).
3. Click **Deploy**.
