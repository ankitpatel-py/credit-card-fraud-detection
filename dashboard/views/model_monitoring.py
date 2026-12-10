import json

import pandas as pd
import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.monitoring_charts import (
    drift_ranking_chart,
    severity_chart,
    distribution_chart,
    alert_rate_chart
)


# ==========================================
# DISPLAY FORMATTING
# ==========================================

def format_number(value, digits=4):

    if value is None:

        return "N/A"

    return f"{value:.{digits}f}"


def prepare_feature_table(features):

    columns = [

        "feature",

        "feature_type",

        "psi",

        "ks_statistic",

        "status",

        "reference_missing_percent",

        "current_missing_percent"
    ]

    return pd.DataFrame(features).reindex(
        columns=columns
    )


# ==========================================
# MONITORING OVERVIEW
# ==========================================

def render_overview(report):

    st.subheader("Monitoring Overview")

    row1 = st.columns(4)

    row1[0].metric(

        "Reference Observations",

        f"{report['reference_size']:,}",

        border=True
    )

    row1[1].metric(

        "Current Observations",

        f"{report['current_size']:,}",

        border=True
    )

    row1[2].metric(

        "Monitored Distributions",

        report["feature_count"],

        border=True
    )

    row1[3].metric(

        "Significant Drift",

        report["significant_count"],

        border=True
    )

    status = report["overall_status"]

    if status == "INSUFFICIENT_SAMPLE":

        st.warning(

            "Insufficient current observations. "

            f"At least "
            f"{report['minimum_current_sample_size']} "

            "observations are required by "
            "the monitoring configuration."
        )

    elif status == "SIGNIFICANT_DRIFT":

        st.error(

            "Significant distribution drift detected. "

            "Investigate affected features."
        )

    elif status == "MODERATE_DRIFT":

        st.warning(
            "Moderate distribution drift detected."
        )

    else:

        st.success(
            "All monitored distributions are stable "
            "under the configured PSI thresholds."
        )

    row2 = st.columns(3)

    row2[0].metric(

        "Stable",

        report["stable_count"],

        border=True
    )

    row2[1].metric(

        "Moderate",

        report["moderate_count"],

        border=True
    )

    row2[2].metric(

        "Significant",

        report["significant_count"],

        border=True
    )

    sample = report["current_sample"]

    st.caption(

        f"Sampling method: "
        f"{sample['sampling_method']}"
    )

    st.caption(

        f"Prediction window: "
        f"{sample['window_start']} — "
        f"{sample['window_end']}"
    )

    left, right = st.columns([1, 2])

    with left:

        st.plotly_chart(

            severity_chart(report),

            width="stretch",

            key="monitoring_severity"
        )

    with right:

        st.plotly_chart(

            drift_ranking_chart(

                report["features"],

                top_n=10
            ),

            width="stretch",

            key="monitoring_overview_ranking"
        )

    with st.expander("Monitoring Warnings"):

        for warning in report["warnings"]:

            st.write("-", warning)


# ==========================================
# FEATURE DRIFT ANALYSIS
# ==========================================

def render_feature_drift(report):

    st.subheader("Feature Drift Analysis")

    features = report["features"]

    col1, col2 = st.columns(2)

    severity = col1.selectbox(

        "Drift Severity",

        options=[

            "All",

            "STABLE",

            "MODERATE",

            "SIGNIFICANT"
        ],

        key="monitoring_severity_filter"
    )

    feature_type = col2.selectbox(

        "Feature Type",

        options=[

            "All",

            "numerical",

            "categorical"
        ],

        key="monitoring_type_filter"
    )

    filtered = [

        item

        for item in features

        if (

            severity == "All"

            or item["status"] == severity
        )

        and (

            feature_type == "All"

            or item["feature_type"] == feature_type
        )
    ]

    if not filtered:

        st.info(
            "No distributions match these filters."
        )

        return

    if len(filtered) > 1:

        top_n = st.slider(

            "Number of Features",

            min_value=1,

            max_value=len(filtered),

            value=min(15, len(filtered)),

            key=(
                f"monitoring_top_n_"
                f"{severity}_{feature_type}"
            )
        )

    else:

        top_n = 1

    st.plotly_chart(

        drift_ranking_chart(
            filtered,
            top_n
        ),

        width="stretch",

        key="monitoring_filtered_ranking"
    )

    table = prepare_feature_table(filtered)

    st.dataframe(

        table,

        hide_index=True,

        width="stretch",

        column_config={

            "psi":
                st.column_config.NumberColumn(
                    "PSI",
                    format="%.6f"
                ),

            "ks_statistic":
                st.column_config.NumberColumn(
                    "KS Statistic",
                    format="%.6f"
                ),

            "reference_missing_percent":
                st.column_config.NumberColumn(
                    "Reference Missing (%)",
                    format="%.2f"
                ),

            "current_missing_percent":
                st.column_config.NumberColumn(
                    "Current Missing (%)",
                    format="%.2f"
                )
        }
    )

    st.divider()

    st.subheader(
        "Individual Feature Distribution"
    )

    feature_map = {

        item["feature"]: item

        for item in filtered
    }

    selected = st.selectbox(

        "Select Feature",

        options=list(feature_map),

        key=(
            f"monitoring_feature_"
            f"{severity}_{feature_type}"
        )
    )

    feature = feature_map[selected]

    metrics = st.columns(3)

    metrics[0].metric(

        "PSI",

        format_number(feature["psi"]),

        border=True
    )

    metrics[1].metric(

        "KS Statistic",

        format_number(
            feature.get("ks_statistic")
        ),

        border=True
    )

    metrics[2].metric(

        "Drift Status",

        feature["status"],

        border=True
    )

    if feature["feature_type"] == "numerical":

        left, right = st.columns(2)

        left.metric(

            "Reference Mean",

            format_number(
                feature.get("reference_mean")
            )
        )

        right.metric(

            "Current Mean",

            format_number(
                feature.get("current_mean")
            )
        )

    else:

        unseen = feature.get(
            "unseen_categories",
            []
        )

        if unseen:

            st.warning(

                "Previously unseen categories: "

                + ", ".join(unseen)
            )

    st.plotly_chart(

        distribution_chart(feature),

        width="stretch",

        key="monitoring_feature_distribution"
    )

    distribution = feature["distribution"]

    st.dataframe(

        pd.DataFrame({

            "Bin / Category":
                distribution["labels"],

            "Reference (%)":
                distribution["reference_percent"],

            "Current (%)":
                distribution["current_percent"]
        }),

        hide_index=True,

        width="stretch"
    )

    st.caption(

        "PSI uses fixed reference-derived bins "
        "and probability smoothing. "

        "High PSI does not prove that model "
        "accuracy has decreased."
    )


# ==========================================
# PREDICTION DRIFT
# ==========================================

def render_prediction_drift(report):

    st.subheader("Prediction Drift Analysis")

    prediction = report["prediction_drift"]

    metrics = st.columns(3)

    metrics[0].metric(

        "Score PSI",

        format_number(prediction["psi"]),

        border=True
    )

    metrics[1].metric(

        "Score KS Statistic",

        format_number(
            prediction["ks_statistic"]
        ),

        border=True
    )

    metrics[2].metric(

        "Score Drift Status",

        prediction["status"],

        border=True
    )

    rates = st.columns(3)

    rates[0].metric(

        "Reference Alert Rate",

        f"{prediction['reference_alert_rate_percent']:.2f}%",

        border=True
    )

    rates[1].metric(

        "Current Alert Rate",

        f"{prediction['current_alert_rate_percent']:.2f}%",

        border=True
    )

    rates[2].metric(

        "Alert Rate Change",

        f"{prediction['alert_rate_change_pp']:+.2f} pp",

        border=True
    )

    st.plotly_chart(

        alert_rate_chart(prediction),

        width="stretch",

        key="monitoring_alert_rates"
    )

    left, right = st.columns(2)

    left.metric(

        "Reference Mean Model Score",

        f"{prediction['reference_mean_score'] * 100:.4f}%"
    )

    right.metric(

        "Current Mean Model Score",

        f"{prediction['current_mean_score'] * 100:.4f}%"
    )

    score_feature = next(

        item

        for item in report["features"]

        if item["feature"] == "fraud_probability"
    )

    st.plotly_chart(

        distribution_chart(score_feature),

        width="stretch",

        key="monitoring_score_distribution"
    )

    st.info(

        "Alert rate measures model classifications, "

        "not verified fraud prevalence. "

        "Model scores are uncalibrated and "

        "should not be interpreted as exact "

        "real-world fraud probabilities."
    )


# ==========================================
# REFERENCE AND EXPORTS
# ==========================================

def render_reference(report):

    st.subheader("Monitoring Reference")

    metadata = report["reference_metadata"]

    columns = st.columns(3)

    columns[0].metric(

        "Reference Size",

        f"{metadata['sample_size']:,}"
    )

    columns[1].metric(

        "Model Version",

        metadata["model_version"]
    )

    columns[2].metric(

        "Decision Threshold",

        f"{metadata['threshold'] * 100:.4f}%"
    )

    st.write("Model:", metadata["model"])

    st.write(
        "Reference source:",
        metadata["source"]
    )

    st.write(
        "Created at:",
        metadata["created_at"]
    )

    st.write("Model Artifact SHA-256")

    st.code(metadata["model_sha256"])

    st.write("Training Source SHA-256")

    st.code(metadata["source_sha256"])

    with st.expander(
        "Complete Reference Metadata"
    ):

        st.json(metadata)

    st.divider()

    st.subheader("Export Monitoring Reports")

    table = prepare_feature_table(
        report["features"]
    )

    table["reference_size"] = (
        report["reference_size"]
    )

    table["current_size"] = (
        report["current_size"]
    )

    table["model_version"] = (
        metadata["model_version"]
    )

    table["generated_at"] = (
        report["generated_at"]
    )

    left, right = st.columns(2)

    left.download_button(

        "Download Drift CSV",

        data=table.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="feature_drift_report.csv",

        mime="text/csv",

        key="download_monitoring_csv"
    )

    right.download_button(

        "Download Complete JSON Report",

        data=json.dumps(

            report,

            indent=2,

            allow_nan=False

        ).encode("utf-8"),

        file_name="monitoring_report.json",

        mime="application/json",

        key="download_monitoring_json"
    )


# ==========================================
# MAIN MONITORING PAGE
# ==========================================

def render(client):

    st.title("Model Monitoring")

    st.caption(

        "Monitor input distributions, "

        "prediction scores and model compatibility."
    )

    st.warning(

        "Demonstration transaction history is "

        "not representative of real banking traffic."
    )

    cache_key = "model_monitoring_report"

    try:

        health = client.monitoring_health()

    except APIError as exc:

        st.error(
            f"Monitoring unavailable: {exc}"
        )

        return

    if health["status"] != "healthy":

        st.error(
            "Monitoring reference is unavailable."
        )

        return

    st.success(

        "Monitoring reference loaded. "

        "Model artifact compatibility verified."
    )

    left, right = st.columns([2, 1])

    with left:

        sample_size = st.number_input(

            "Requested Current Sample Size",

            min_value=1,

            max_value=10000,

            value=1000,

            step=100,

            key="monitoring_sample_size"
        )

    with right:

        st.caption(

            "Latest compatible stored predictions. "

            "Maximum: 10,000."
        )

    if st.button(

        "Generate Monitoring Report",

        type="primary",

        key="generate_monitoring_report"
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        try:

            with st.spinner(
                "Analyzing distributions..."
            ):

                report = client.monitoring_drift(

                    sample_size=int(sample_size)
                )

            st.session_state[cache_key] = {

                "report": report,

                "requested_size": int(sample_size)
            }

        except APIError as exc:

            st.error(str(exc))

    cached = st.session_state.get(cache_key)

    if cached is None:

        st.info(

            "Choose a sample size and click "

            "Generate Monitoring Report."
        )

        return

    report = cached["report"]

    # Prevent reuse across known model versions.

    if (

        report["reference_metadata"]["model_version"]

        != health["model_version"]
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        st.warning(

            "The model version has changed. "

            "Generate a new monitoring report."
        )

        return

    if cached["requested_size"] != int(sample_size):

        st.warning(

            "The sample configuration has changed. "

            "Generate a new report to apply it."
        )

    st.caption(

        f"Report generated: {report['generated_at']} | "

        f"Requested: {cached['requested_size']:,} | "

        f"Analyzed: {report['current_size']:,}"
    )

    tabs = st.tabs([

        "Overview",

        "Feature Drift",

        "Prediction Drift",

        "Reference & Exports"
    ])

    with tabs[0]:

        render_overview(report)

    with tabs[1]:

        render_feature_drift(report)

    with tabs[2]:

        render_prediction_drift(report)

    with tabs[3]:

        render_reference(report)

    if st.button(

        "Clear Monitoring Report",

        key="clear_monitoring_report"
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        st.rerun()
