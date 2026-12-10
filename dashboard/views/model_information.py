import streamlit as st


def render(client):

    st.title("Model Information")

    info = client.model_info()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Version",
        info["version"],
        border=True
    )

    col2.metric(
        "Decision Threshold",
        f"{info['threshold'] * 100:.4f}%",
        border=True
    )

    col3.metric(
        "Model Features",
        info["feature_count"],
        border=True
    )

    st.divider()

    st.subheader("Model Configuration")

    st.json(info)

    st.subheader("Decision Logic")

    st.latex(
        r"\hat{y} = "
        r"\begin{cases}"
        r"1 & p \geq t \\"
        r"0 & p < t"
        r"\end{cases}"
    )

    st.write(
        f"Current model: **{info['model']}**"
    )

    st.write(
        f"Calibration: **{info['calibration']}**"
    )

    st.info(
        "The current decision threshold was selected "
        "using cost-sensitive optimization. A flagged "
        "prediction does not establish confirmed fraud."
    )
