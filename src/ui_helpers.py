import os
import plotly.graph_objects as go
import streamlit as st

from src.data import SEGMENT_COLORS, SEGMENT_DESCRIPTIONS, SEGMENT_RECOMMENDATIONS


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
        st.image(path, caption=caption, width="stretch")


def apply_theme(dark_mode: bool) -> str:
    """Inject light/dark CSS theme and sidebar navigation box styling."""
    nav_box_css = """
        section[data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.6rem 0.9rem !important;
            font-weight: 500 !important;
            transition: all 0.18s ease-in-out !important;
        }
        section[data-testid="stSidebar"] div.stButton > button p {
            margin: 0 !important;
            font-size: 0.92rem !important;
        }
    """
    if dark_mode:
        st.markdown(
            f"""
            <style>
            .stApp {{ background-color: #0F172A; color: #F8FAFC; }}
            section[data-testid="stSidebar"] {{ background-color: #1E293B; color: #F8FAFC; }}
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: #F8FAFC; }}
            .stMarkdown, .stCaption, h1, h2, h3, p, label {{ color: #F8FAFC !important; }}
            {nav_box_css}
            section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {{
                background-color: #0F172A !important;
                border: 1px solid #334155 !important;
                color: #E2E8F0 !important;
            }}
            section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {{
                background-color: #273549 !important;
                border-color: #60A5FA !important;
            }}
            section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
                background: linear-gradient(90deg, #2563EB, #3B82F6) !important;
                border: 1px solid #60A5FA !important;
                color: #FFFFFF !important;
                box-shadow: 0 2px 8px rgba(37, 99, 235, 0.35) !important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
        return "plotly_dark"

    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: #FFFFFF; color: #0F172A; }}
        section[data-testid="stSidebar"] {{ background-color: #F1F5F9; color: #0F172A; }}
        {nav_box_css}
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {{
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            color: #1E293B !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {{
            background-color: #EFF6FF !important;
            border-color: #3B82F6 !important;
            color: #1D4ED8 !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #2563EB, #3B82F6) !important;
            border: 1px solid #2563EB !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return "plotly_white"


def render_segment_guide() -> None:
    """Render 3 color-coded cards explaining what each customer cluster means."""
    st.markdown("#### What Each Customer Cluster Means")
    cols = st.columns(3)
    for col, (seg_name, desc) in zip(cols, SEGMENT_DESCRIPTIONS.items()):
        color = SEGMENT_COLORS[seg_name]
        action = SEGMENT_RECOMMENDATIONS[seg_name]
        with col:
            st.markdown(
                f"""
                <div style="
                    border: 1px solid rgba(148, 163, 184, 0.35);
                    border-top: 4px solid {color};
                    border-radius: 10px;
                    padding: 0.9rem 1rem;
                    height: 100%;
                ">
                    <div style="font-weight: 700; font-size: 1.02rem; color: {color}; margin-bottom: 0.4rem;">
                        {seg_name}
                    </div>
                    <div style="font-size: 0.88rem; line-height: 1.45; margin-bottom: 0.55rem;">
                        {desc}
                    </div>
                    <div style="font-size: 0.82rem; opacity: 0.85;">
                        <strong>Best Action:</strong> {action}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
