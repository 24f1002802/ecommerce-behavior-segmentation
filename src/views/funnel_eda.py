import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data import CATEGORIES_DF, FUNNEL_DF, NOV_ANOMALY_DF
from src.ui_helpers import show_asset, style_fig


def render_funnel_eda(plotly_template: str) -> None:
    """Render Page 2: Funnel & EDA Insights."""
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
        st.plotly_chart(style_fig(fig_funnel, plotly_template, height=390), width="stretch")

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
        st.plotly_chart(style_fig(fig_cat, plotly_template, height=350), width="stretch")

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
    st.plotly_chart(style_fig(fig_anom, plotly_template, height=380), width="stretch")

    with st.expander("View Original Notebook EDA Charts (Daily Trend, Top Brands & Peak Hours)"):
        show_asset("eda_daily_trend.png", "Daily Clickstream & Revenue Trend")
        show_asset("top_brands_hourly.png", "Top Revenue Brands (Apple, Samsung, Xiaomi) & Peak Shopping Hours (UTC)")
