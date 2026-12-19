import os
import streamlit as st

from src.ui_helpers import apply_theme
from src.views.analyze_dataset import render_analyze_dataset
from src.views.funnel_eda import render_funnel_eda
from src.views.overview import render_overview
from src.views.recommendations import render_recommendations
from src.views.segments_ml import render_segments_ml
from src.views.simulator import render_simulator

st.set_page_config(
    page_title="E-Commerce Customer Segmentation & Funnel Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar (Theme & Dataset Info)
# ---------------------------------------------------------------------------
st.sidebar.title("Settings")
dark_mode = st.sidebar.toggle("Dark Mode", value=False)
plotly_template = apply_theme(dark_mode)

PAGES = [
    ("Overview & Data Quality", "📊", lambda: render_overview(plotly_template)),
    ("Funnel & EDA Insights", "🛍️", lambda: render_funnel_eda(plotly_template)),
    ("Customer Segments & ML", "🎯", lambda: render_segments_ml(plotly_template)),
    ("Segment Simulator", "🧪", lambda: render_simulator(plotly_template)),
    ("Analyze Your Dataset", "📂", lambda: render_analyze_dataset(plotly_template)),
    ("Business Recommendations", "💡", render_recommendations),
]

if "active_page" not in st.session_state:
    st.session_state.active_page = PAGES[0][0]

st.sidebar.markdown("---")
st.sidebar.markdown("##### Dataset Details")
st.sidebar.markdown(
    "**Dataset:** [REES46 Multi-Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)  \n"
    "**Source:** [REES46 Open CDP](https://rees46.com/en/open-cdp)  \n"
    "**Volume:** 109,950,743 Events (14.68 GB)  \n"
    "**Buyers Segmented:** 697,470  \n"
    "**Engine:** DuckDB + Scikit-Learn"
)

report_path = os.path.join("report", "ecommerce-behavior-segmentation-report.pdf")
if os.path.exists(report_path):
    st.sidebar.markdown("---")
    st.sidebar.markdown("##### Project Report")
    with open(report_path, "rb") as pdf_file:
        st.sidebar.download_button(
            label="📄 Download Project Report (PDF)",
            data=pdf_file.read(),
            file_name="ecommerce-behavior-segmentation-report.pdf",
            mime="application/pdf",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Header, Top Navigation & Page Dispatch
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([3.2, 1.3])
with hdr_left:
    st.title("E-Commerce Customer Segmentation & Funnel Analytics")
    st.caption("Out-of-core analytics & unsupervised ML on 110M+ clickstream events (Oct–Nov 2019)")
with hdr_right:
    st.markdown(
        """
        <div style="
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            margin-top: 0.6rem;
            font-size: 0.85rem;
            line-height: 1.45;
        ">
            <div style="font-weight: 700; font-size: 0.95rem;">Shubham Yadav</div>
            <div style="opacity: 0.8; margin-bottom: 0.4rem;">IIT Madras · BS Data Science</div>
            <a href="https://github.com/24f1002802/ecommerce-behavior-segmentation" target="_blank"
               style="text-decoration: none; font-weight: 600; color: #3B82F6; margin-right: 0.75rem;">GitHub ↗</a>
            <a href="https://www.linkedin.com/in/shubham-yadav-402483345" target="_blank"
               style="text-decoration: none; font-weight: 600; color: #0A66C2;">LinkedIn ↗</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

nav_cols = st.columns(len(PAGES))
for col, (name, icon, _) in zip(nav_cols, PAGES):
    is_active = st.session_state.active_page == name
    with col:
        if st.button(
            f"{icon} {name}",
            key=f"nav_{name}",
            width="stretch",
            type="primary" if is_active else "secondary",
        ):
            st.session_state.active_page = name
            st.rerun()

st.markdown("---")

page_handlers = {name: handler for name, _, handler in PAGES}
try:
    page_handlers[st.session_state.active_page]()
except Exception as exc:
    st.error(
        "Something went wrong while rendering this section. "
        "Please check your uploaded file or selections and try again."
    )
    with st.expander("Technical details"):
        st.code(str(exc))
