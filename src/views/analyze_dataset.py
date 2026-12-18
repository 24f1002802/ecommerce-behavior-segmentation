import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import FEATURE_SPECS, SEGMENT_COLORS, SEGMENT_RECOMMENDATIONS
from src.model import classify_dataframe
from src.ui_helpers import render_segment_guide, style_fig


MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety limit for Streamlit Cloud memory


def _sanitize_csv_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula injection in string columns before CSV export."""
    safe_df = df.copy()
    formula_prefixes = ("=", "+", "-", "@", "\t", "\r")
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].apply(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(formula_prefixes) else v
        )
    return safe_df


def _read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Read CSV with automatic delimiter detection (comma, semicolon, tab, pipe, colon)."""
    best_sep = None
    best_cols = 1
    for sep in [",", ";", "\t", "|", ":"]:
        try:
            uploaded_file.seek(0)
            sample = pd.read_csv(uploaded_file, sep=sep, nrows=5)
            if len(sample.columns) > best_cols:
                best_cols = len(sample.columns)
                best_sep = sep
        except Exception:
            continue

    uploaded_file.seek(0)
    if best_sep is not None:
        return pd.read_csv(uploaded_file, sep=best_sep)

    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
        if len(df.columns) > 1:
            return df
    except Exception:
        pass

    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file)


def _enrich_known_datasets(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived Total_Spend / Total_Purchases columns when multi-column spend/purchase fields exist."""
    enriched = df.copy()
    mnt_cols = [c for c in enriched.columns if c.startswith("Mnt") and pd.api.types.is_numeric_dtype(enriched[c])]
    if mnt_cols and "Total_Spend" not in enriched.columns:
        enriched["Total_Spend"] = enriched[mnt_cols].sum(axis=1)

    purch_cols = [
        c for c in ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
        if c in enriched.columns and pd.api.types.is_numeric_dtype(enriched[c])
    ]
    if purch_cols and "Total_Purchases" not in enriched.columns:
        enriched["Total_Purchases"] = enriched[purch_cols].sum(axis=1)
    return enriched


def _auto_match_columns(csv_cols: list[str], unmapped_label: str) -> dict[str, str]:
    """Match CSV column names to model feature keys using exact aliases then substring hints."""
    lower_lookup = {col.lower().strip(): col for col in csv_cols}
    used: set[str] = set()
    matched: dict[str, str] = {}

    for feat_key, _, _, aliases in FEATURE_SPECS:
        found = next((lower_lookup[a] for a in aliases if a in lower_lookup and lower_lookup[a] not in used), None)
        if found is None:
            found = next(
                (col for col in csv_cols if col not in used and any(alias in col.lower().strip() for alias in aliases)),
                None,
            )
        if found is not None:
            matched[feat_key] = found
            used.add(found)
        else:
            matched[feat_key] = unmapped_label
    return matched


def render_analyze_dataset(plotly_template: str) -> None:
    """Render Page 5: Analyze Your Dataset."""
    st.markdown("### Analyze Your Own Customer Dataset")
    st.write(
        "Upload a customer-level CSV file to segment your customers using the trained RFM + behavioral centroids. "
        "Your CSV can have **more than 6 columns** (extra columns are kept in the output) or **fewer than 6 columns** "
        "(the model scores using whichever features you map)."
    )

    with st.expander("Download a sample CSV template"):
        sample_df = pd.DataFrame(
            {
                "customer_id": ["CUST-101", "CUST-102", "CUST-103", "CUST-104"],
                "recency": [5, 29, 25, 12],
                "frequency": [6, 1, 1, 4],
                "monetary": [2400.0, 180.0, 520.0, 1650.0],
                "total_views": [110, 85, 6, 75],
                "total_carts": [12, 3, 1, 8],
                "conv_rate": [0.40, 0.12, 0.75, 0.35],
            }
        )
        st.dataframe(sample_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Sample Template CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_customers_template.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is None:
        return

    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error(
            f"File size ({uploaded_file.size / (1024 * 1024):.1f} MB) exceeds the 50 MB limit. "
            "Please upload a smaller or aggregated customer-level CSV."
        )
        return

    try:
        user_df = _read_uploaded_csv(uploaded_file)
        user_df = _enrich_known_datasets(user_df)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}")
        return

    if user_df.empty:
        st.warning("The uploaded CSV file is empty.")
        return

    st.success(f"Loaded **{len(user_df):,} rows** and **{len(user_df.columns)} columns**.")

    st.markdown("#### 1. Map Your Columns to Model Features")
    st.caption("Select the matching column from your CSV for each feature, or click **Auto-Select Columns**.")

    unmapped_label = "(Not in dataset)"
    csv_cols = list(user_df.columns)
    options = [unmapped_label] + csv_cols
    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"

    # Reset dropdown state when a different CSV is uploaded
    if st.session_state.get("_last_uploaded_file") != file_sig:
        auto_defaults = _auto_match_columns(csv_cols, unmapped_label)
        for feat_key, col_val in auto_defaults.items():
            st.session_state[f"map_{feat_key}"] = col_val
        st.session_state["_last_uploaded_file"] = file_sig

    btn_c1, btn_c2, _ = st.columns([1.7, 1.2, 3.1])
    with btn_c1:
        if st.button("✨ Auto-Select Columns", width="stretch"):
            auto_defaults = _auto_match_columns(csv_cols, unmapped_label)
            matched_count = sum(1 for v in auto_defaults.values() if v != unmapped_label)
            for feat_key, col_val in auto_defaults.items():
                st.session_state[f"map_{feat_key}"] = col_val
            if matched_count == 0:
                st.session_state["_auto_select_msg"] = (
                    "No matching customer RFM columns were found in this CSV. "
                    "Please upload a customer-level dataset (with columns like recency, frequency, spend/monetary, views, carts) or map columns manually."
                )
            else:
                st.session_state["_auto_select_msg"] = None
            st.rerun()
    with btn_c2:
        if st.button("Clear Mapping", width="stretch"):
            for feat_key, _, _, _ in FEATURE_SPECS:
                st.session_state[f"map_{feat_key}"] = unmapped_label
            st.session_state["_auto_select_msg"] = None
            st.rerun()

    if st.session_state.get("_auto_select_msg"):
        st.warning(st.session_state["_auto_select_msg"])

    col_mapping: dict[str, str] = {}
    map_cols = st.columns(3)
    for idx, (feat_key, feat_label, _, _) in enumerate(FEATURE_SPECS):
        if st.session_state.get(f"map_{feat_key}") not in options:
            st.session_state[f"map_{feat_key}"] = unmapped_label
        with map_cols[idx % 3]:
            chosen = st.selectbox(feat_label, options=options, key=f"map_{feat_key}")
            if chosen != unmapped_label:
                col_mapping[feat_key] = chosen

    if len(set(col_mapping.values())) < len(col_mapping):
        st.warning("Each CSV column should be mapped to only one model feature. Please remove duplicate selections.")
        return

    if len(col_mapping) < 2:
        st.info("Please map at least **2 features** (e.g., `Recency` and `Monetary`) to run segmentation.")
        return

    if len(col_mapping) < len(FEATURE_SPECS):
        st.warning(
            f"Scoring with **{len(col_mapping)} of 6** features using only the mapped centroid dimensions. "
            "Accuracy is best when all 6 features are provided."
        )

    segmented_df = classify_dataframe(user_df, col_mapping)
    valid_df = segmented_df[segmented_df["Predicted Segment"] != "Insufficient Data"].copy()
    skipped_count = len(segmented_df) - len(valid_df)

    if skipped_count > 0:
        st.warning(
            f"{skipped_count:,} row(s) had missing or non-numeric values in mapped columns and were marked `Insufficient Data`."
        )

    if valid_df.empty:
        st.error("No valid numeric rows were found for the mapped columns.")
        return

    st.markdown("---")
    st.markdown("#### 2. Segmentation Overview & Key Metrics")

    seg_counts = valid_df["Predicted Segment"].value_counts()
    total_valid = len(valid_df)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Customers Segmented", f"{total_valid:,}")
    kpi2.metric(
        "VIP Loyalists",
        f"{seg_counts.get('VIP Loyalists', 0):,}",
        f"{seg_counts.get('VIP Loyalists', 0) / total_valid * 100:.1f}%",
    )
    kpi3.metric(
        "Window-Shoppers",
        f"{seg_counts.get('Window-Shoppers', 0):,}",
        f"{seg_counts.get('Window-Shoppers', 0) / total_valid * 100:.1f}%",
    )
    kpi4.metric(
        "Direct / High-Intent",
        f"{seg_counts.get('Direct / High-Intent', 0):,}",
        f"{seg_counts.get('Direct / High-Intent', 0) / total_valid * 100:.1f}%",
    )

    render_segment_guide()

    st.markdown("#### 3. Visual Analysis")
    chart_c1, chart_c2 = st.columns(2)

    with chart_c1:
        dist_summary = (
            valid_df["Predicted Segment"]
            .value_counts()
            .rename_axis("Segment")
            .reset_index(name="Customers")
        )
        fig_pie = px.pie(
            dist_summary,
            names="Segment",
            values="Customers",
            hole=0.45,
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Customer Segment Distribution",
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_pie, plotly_template, height=380), width="stretch")

    mapped_keys = list(col_mapping.keys())
    label_by_key = {k: lbl for k, lbl, _, _ in FEATURE_SPECS}

    with chart_c2:
        norm_rows = []
        for seg_name, seg_group in valid_df.groupby("Predicted Segment"):
            for k in mapped_keys:
                col_name = col_mapping[k]
                col_vals = pd.to_numeric(valid_df[col_name], errors="coerce")
                overall_mean = col_vals.mean()
                seg_mean = pd.to_numeric(seg_group[col_name], errors="coerce").mean()
                rel_index = (seg_mean / overall_mean) if overall_mean and overall_mean > 0 else 0.0
                norm_rows.append(
                    {
                        "Segment": seg_name,
                        "Feature": label_by_key[k],
                        "Relative Index (1.0 = Avg)": rel_index,
                        "Segment Mean": seg_mean,
                    }
                )
        norm_df = pd.DataFrame(norm_rows)
        fig_profile = px.bar(
            norm_df,
            x="Feature",
            y="Relative Index (1.0 = Avg)",
            color="Segment",
            barmode="group",
            color_discrete_map=SEGMENT_COLORS,
            hover_data={"Segment Mean": ":.2f", "Relative Index (1.0 = Avg)": ":.2f"},
            title="Segment Feature Profile (Relative to Dataset Average)",
        )
        fig_profile.add_hline(y=1.0, line_dash="dot", line_color="#94A3B8")
        st.plotly_chart(style_fig(fig_profile, plotly_template, height=380), width="stretch")

    st.markdown("##### Revenue / Volume Contribution & Segment Radar")
    biz_c1, biz_c2 = st.columns(2)

    with biz_c1:
        if "monetary" in col_mapping:
            mon_col = col_mapping["monetary"]
            valid_df[mon_col] = pd.to_numeric(valid_df[mon_col], errors="coerce")
            rev_df = (
                valid_df.groupby("Predicted Segment")[mon_col]
                .sum()
                .rename_axis("Segment")
                .reset_index(name="Total Spend ($)")
            )
            rev_df["Revenue Share (%)"] = (rev_df["Total Spend ($)"] / rev_df["Total Spend ($)"].sum() * 100).round(1)
            fig_rev = px.bar(
                rev_df.sort_values("Total Spend ($)", ascending=True),
                x="Total Spend ($)",
                y="Segment",
                orientation="h",
                color="Segment",
                text="Revenue Share (%)",
                color_discrete_map=SEGMENT_COLORS,
                title="Total Revenue Contribution by Segment ($ & % Share)",
            )
            fig_rev.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_rev.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_rev, plotly_template, height=380), width="stretch")
        elif "frequency" in col_mapping:
            freq_col = col_mapping["frequency"]
            valid_df[freq_col] = pd.to_numeric(valid_df[freq_col], errors="coerce")
            ord_df = (
                valid_df.groupby("Predicted Segment")[freq_col]
                .sum()
                .rename_axis("Segment")
                .reset_index(name="Total Purchases")
            )
            fig_ord = px.bar(
                ord_df.sort_values("Total Purchases", ascending=True),
                x="Total Purchases",
                y="Segment",
                orientation="h",
                color="Segment",
                text_auto=".2s",
                color_discrete_map=SEGMENT_COLORS,
                title="Total Purchase Volume by Segment",
            )
            fig_ord.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_ord, plotly_template, height=380), width="stretch")
        else:
            fig_cnt = px.bar(
                dist_summary.sort_values("Customers", ascending=True),
                x="Customers",
                y="Segment",
                orientation="h",
                color="Segment",
                text_auto=",",
                color_discrete_map=SEGMENT_COLORS,
                title="Customer Count by Segment",
            )
            fig_cnt.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_cnt, plotly_template, height=380), width="stretch")

    with biz_c2:
        if len(mapped_keys) >= 3:
            seg_means = (
                valid_df.groupby("Predicted Segment")[[col_mapping[k] for k in mapped_keys]]
                .mean(numeric_only=True)
            )
            fig_radar = go.Figure()
            radar_labels = [label_by_key[k] for k in mapped_keys]
            for seg_name, row in seg_means.iterrows():
                norm_vals = [
                    float(row[col_mapping[k]] / seg_means[col_mapping[k]].max())
                    if seg_means[col_mapping[k]].max() > 0
                    else 0.0
                    for k in mapped_keys
                ]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=norm_vals + [norm_vals[0]],
                        theta=radar_labels + [radar_labels[0]],
                        fill="toself",
                        name=seg_name,
                        line_color=SEGMENT_COLORS.get(seg_name, "#3B82F6"),
                        opacity=0.65,
                    )
                )
            fig_radar.update_layout(
                title="Normalized Segment Radar (Relative to Max Segment Mean)",
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
            )
            st.plotly_chart(style_fig(fig_radar, plotly_template, height=380), width="stretch")
        else:
            st.info("Map at least 3 features to display the multi-axis Segment Radar chart.")

    st.markdown("##### Customer Scatter Explorer & Feature Distribution")
    mapped_labels = [label_by_key[k] for k in mapped_keys]
    key_by_label = {label_by_key[k]: k for k in mapped_keys}
    size_options = ["(None)"] + mapped_labels

    if st.session_state.get("scatter_x") not in mapped_labels:
        st.session_state["scatter_x"] = mapped_labels[0]
    if st.session_state.get("scatter_y") not in mapped_labels:
        st.session_state["scatter_y"] = mapped_labels[2 if len(mapped_labels) > 2 else 1]
    if st.session_state.get("scatter_size") not in size_options:
        st.session_state["scatter_size"] = "(None)"
    if st.session_state.get("box_feat") not in mapped_labels:
        st.session_state["box_feat"] = mapped_labels[2 if len(mapped_labels) > 2 else 0]

    exp_c1, exp_c2 = st.columns(2)

    with exp_c1:
        sc_c1, sc_c2, sc_c3 = st.columns(3)
        with sc_c1:
            x_label = st.selectbox("X-Axis", mapped_labels, key="scatter_x")
        with sc_c2:
            y_label = st.selectbox("Y-Axis", mapped_labels, key="scatter_y")
        with sc_c3:
            size_label = st.selectbox("Bubble Size", size_options, key="scatter_size")

        x_col = col_mapping[key_by_label[x_label]]
        y_col = col_mapping[key_by_label[y_label]]
        size_col = col_mapping[key_by_label[size_label]] if size_label != "(None)" else None
        plot_df = valid_df.sample(n=10_000, random_state=42) if len(valid_df) > 10_000 else valid_df
        if size_col is not None:
            plot_df = plot_df.copy()
            plot_df[size_col] = pd.to_numeric(plot_df[size_col], errors="coerce").clip(lower=0).fillna(0)
            if plot_df[size_col].max() <= 0:
                size_col = None
                st.caption("Bubble Size column has no positive values; showing uniform marker sizes.")

        fig_scatter = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            size=size_col,
            color="Predicted Segment",
            color_discrete_map=SEGMENT_COLORS,
            opacity=0.75,
            title=f"{x_label} vs. {y_label} by Segment",
        )
        st.plotly_chart(style_fig(fig_scatter, plotly_template, height=400), width="stretch")

    with exp_c2:
        box_label = st.selectbox("Distribution Feature (Box Plot)", mapped_labels, key="box_feat")
        box_col = col_mapping[key_by_label[box_label]]
        box_df = valid_df.sample(n=10_000, random_state=42) if len(valid_df) > 10_000 else valid_df
        fig_box = px.box(
            box_df,
            x="Predicted Segment",
            y=box_col,
            color="Predicted Segment",
            color_discrete_map=SEGMENT_COLORS,
            title=f"{box_label} Spread & Outliers by Segment",
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_box, plotly_template, height=400), width="stretch")

    if len(valid_df) > 10_000:
        st.caption("Showing a 10,000-customer random sample in the scatter/box plots; summary stats and downloads use all rows.")

    st.markdown("#### 4. Segment Summary & Recommendations")
    agg_dict = {"Customers": ("Predicted Segment", "count")}
    for k in mapped_keys:
        col_name = col_mapping[k]
        valid_df[col_name] = pd.to_numeric(valid_df[col_name], errors="coerce")
        agg_dict[f"Avg {label_by_key[k]}"] = (col_name, "mean")

    summary_table = valid_df.groupby("Predicted Segment").agg(**agg_dict).reset_index()
    summary_table["Share (%)"] = (summary_table["Customers"] / total_valid * 100).round(2)
    summary_table["Recommended Action"] = summary_table["Predicted Segment"].map(SEGMENT_RECOMMENDATIONS)
    ordered_cols = (
        ["Predicted Segment", "Customers", "Share (%)"]
        + [f"Avg {label_by_key[k]}" for k in mapped_keys]
        + ["Recommended Action"]
    )
    summary_table = summary_table[ordered_cols]
    st.dataframe(summary_table.round(2), width="stretch", hide_index=True)

    st.markdown("#### 5. Inspect & Download Results")
    selected_segs = st.multiselect(
        "Filter table by segment",
        options=list(segmented_df["Predicted Segment"].unique()),
        default=list(segmented_df["Predicted Segment"].unique()),
    )
    filtered_df = segmented_df[segmented_df["Predicted Segment"].isin(selected_segs)]
    st.dataframe(filtered_df.head(500), width="stretch", hide_index=True)
    if len(filtered_df) > 500:
        st.caption("Showing first 500 rows in preview. Use the download button below to export all rows.")

    dl_c1, dl_c2 = st.columns(2)
    with dl_c1:
        st.download_button(
            label="Download Segmented CSV (All Rows)",
            data=_sanitize_csv_for_export(segmented_df).to_csv(index=False).encode("utf-8"),
            file_name="segmented_customers.csv",
            mime="text/csv",
            type="primary",
        )
    with dl_c2:
        rounded_summary = summary_table.round(2)
        headers = list(rounded_summary.columns)
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in rounded_summary.iterrows():
            md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        md_report = (
            "# Customer Segmentation Analysis Summary\n\n"
            f"- **Total Rows Uploaded:** {len(user_df):,}\n"
            f"- **Customers Segmented:** {total_valid:,}\n"
            f"- **Features Mapped ({len(col_mapping)}/6):** {', '.join(mapped_labels)}\n\n"
            "## Segment Breakdown\n\n"
            + "\n".join(md_lines)
            + "\n"
        )
        st.download_button(
            label="Download Summary Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="segmentation_summary.md",
            mime="text/markdown",
        )
