from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.global_shap_charts import (
    global_importance_chart,
    class_comparison_chart,
    signed_influence_chart
)


def render(client):

    st.subheader("Global Model Explainability")

    st.caption(
        "Aggregate TreeSHAP contributions across "
        "recent compatible stored predictions."
    )

    st.info(
        "The sample describes demonstration "
        "transactions, not a representative "
        "real-world population."
    )

    cache_key = "global_shap_analysis"

    # ==========================================
    # SAMPLE CONFIGURATION
    # ==========================================

    col1, col2 = st.columns([2, 1])

    with col1:

        sample_size = st.number_input(

            "Requested Sample Size",

            min_value=1,

            max_value=200,

            value=50,

            step=1,

            key="global_shap_sample_size"
        )

    with col2:

        st.caption(
            "Maximum 200 predictions per request."
        )

    calculate = st.button(

        "Calculate Global SHAP",

        type="primary",

        key="calculate_global_shap"
    )

    if calculate:

        st.session_state.pop(
            cache_key,
            None
        )

        try:

            with st.spinner(
                "Computing batch SHAP contributions..."
            ):

                result = client.global_shap(

                    sample_size=int(sample_size)
                )

            st.session_state[cache_key] = {

                "result": result,

                "requested_size": int(sample_size),

                "generated_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

        except APIError as exc:

            st.error(str(exc))

    cached = st.session_state.get(cache_key)

    if cached is None:

        st.info(
            "Select a sample size and click "
            "Calculate Global SHAP."
        )

        return

    if cached["requested_size"] != int(sample_size):

        st.warning(
            "Sample size has changed. Calculate "
            "Global SHAP again to update the results."
        )

    result = cached["result"]

    st.caption(
        f"Calculated at: {cached['generated_at']} | "
        f"Requested sample: {cached['requested_size']}"
    )

    # ==========================================
    # SUMMARY METRICS
    # ==========================================

    columns = st.columns(4)

    columns[0].metric(

        "Analyzed Predictions",

        result["sample_size"],

        border=True
    )

    columns[1].metric(

        "Transformed Features",

        result["feature_count"],

        border=True
    )

    columns[2].metric(

        "Flagged Predictions",

        result["flagged_count"],

        border=True
    )

    columns[3].metric(

        "Unflagged Predictions",

        result["legitimate_count"],

        border=True
    )

    if result["sample_size"] < cached["requested_size"]:

        st.caption(
            "Fewer compatible stored predictions "
            "were available than requested."
        )

    st.caption(
        f"Model: {result['model']} | "
        f"Version: {result['model_version']} | "
        f"Threshold: {result['threshold'] * 100:.4f}%"
    )

    # ==========================================
    # MATHEMATICAL VERIFICATION
    # ==========================================

    if (

        result["max_margin_error"] < 1e-5

        and result["max_score_error"] < 1e-6
    ):

        st.success(
            "All sampled historical predictions "
            "passed reconstruction verification."
        )

    else:

        st.error(
            "Unexpected reconstruction error."
        )

    with st.expander("Mathematical Verification"):

        st.write(
            "Maximum raw-margin error:",
            result["max_margin_error"]
        )

        st.write(
            "Maximum score reconstruction error:",
            result["max_score_error"]
        )

        st.write(
            "Mean baseline value:",
            result["mean_base_value"]
        )

        st.write(
            "Sampling method:",
            result["sampling_method"]
        )

    # ==========================================
    # CHART CONFIGURATION
    # ==========================================

    groups = ["Overall"]

    if result["flagged_count"] > 0:

        groups.append("Flagged")

    if result["legitimate_count"] > 0:

        groups.append("Unflagged")

    group = st.radio(

        "Feature Importance Group",

        options=groups,

        horizontal=True,

        key="global_shap_group"
    )

    top_n = st.slider(

        "Number of Features",

        min_value=1,

        max_value=result["feature_count"],

        value=min(
            15,
            result["feature_count"]
        ),

        key="global_shap_top_features"
    )

    st.plotly_chart(

        global_importance_chart(

            result,

            top_n=top_n,

            group=group
        ),

        width="stretch",

        key="global_importance_chart"
    )

    # ==========================================
    # CLASS COMPARISON
    # ==========================================

    if (

        result["flagged_count"] > 0

        and result["legitimate_count"] > 0
    ):

        st.plotly_chart(

            class_comparison_chart(

                result,

                top_n=top_n
            ),

            width="stretch",

            key="global_class_comparison"
        )

    else:

        st.info(
            "Class comparison requires both "
            "flagged and unflagged predictions."
        )

    # ==========================================
    # SIGNED INFLUENCE
    # ==========================================

    st.plotly_chart(

        signed_influence_chart(

            result,

            top_n=top_n
        ),

        width="stretch",

        key="global_signed_influence"
    )

    # ==========================================
    # FEATURE STATISTICS
    # ==========================================

    st.subheader("Complete Feature Statistics")

    df = pd.DataFrame(
        result["importance"]
    )

    st.dataframe(

        df,

        hide_index=True,

        width="stretch",

        column_config={

            "mean_abs_shap":
                st.column_config.NumberColumn(
                    "Mean Absolute SHAP",
                    format="%.6f"
                ),

            "mean_shap":
                st.column_config.NumberColumn(
                    "Mean Signed SHAP",
                    format="%.6f"
                ),

            "flagged_mean_abs_shap":
                st.column_config.NumberColumn(
                    "Flagged Importance",
                    format="%.6f"
                ),

            "legitimate_mean_abs_shap":
                st.column_config.NumberColumn(
                    "Unflagged Importance",
                    format="%.6f"
                )
        }
    )

    # Include sample metadata in CSV

    export = df.copy()

    for field in [

        "sample_size",

        "requested_sample_size",

        "flagged_count",

        "legitimate_count",

        "model",

        "model_version",

        "threshold",

        "sampling_method"

    ]:

        export[field] = result[field]

    export["generated_at"] = cached["generated_at"]

    st.download_button(

        "Download Global SHAP CSV",

        data=export.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="global_shap_importance.csv",

        mime="text/csv",

        key="download_global_shap"
    )

    st.caption(
        "SHAP importance describes the model's "
        "behaviour on the selected sample. "
        "It does not establish causation. "
        "Groups use predicted classes, not "
        "verified fraud labels."
    )

    if st.button(

        "Clear Global SHAP Results",

        key="clear_global_shap"
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        st.rerun()
