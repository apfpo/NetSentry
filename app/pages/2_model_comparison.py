from pathlib import Path

import streamlit as st

from src.models.evaluate import MODEL_DIR, MODELS, VALIDATION_FILE, evaluate_models

st.title("Model Comparison")
st.caption("Compare trained IoT network anomaly detection models.")

st.info(
    "Results are calculated on the validation dataset. "
    "Final test and unseen-attack evaluation are not included."
)

required_files = [
    VALIDATION_FILE,
    *[MODEL_DIR / filename for filename in MODELS.values()],
]

missing_files = [path for path in required_files if not Path(path).is_file()]

if missing_files:
    st.warning("Model comparison is not available yet.")

    st.write("Missing files:")
    for path in missing_files:
        st.code(str(path))

    st.stop()

if st.button("Run Model Evaluation", type="primary"):
    with st.spinner("Evaluating models..."):
        try:
            results = evaluate_models()
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Evaluation failed: {exc}")
            st.stop()

    st.session_state["model_comparison_results"] = results

if "model_comparison_results" not in st.session_state:
    st.info("Click Run Model Evaluation to compare trained models.")
    st.stop()

results = st.session_state["model_comparison_results"]

st.subheader("Performance Overview")


display_results = results[
    [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "Latency (ms/record)",
    ]
].copy()

percentage_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "FPR",
]

display_results[percentage_columns] = display_results[percentage_columns] * 100

st.dataframe(
    display_results,
    width="stretch",
    hide_index=True,
    column_config={
        "Accuracy": st.column_config.NumberColumn(
            "Accuracy (%)",
            format="%.2f",
        ),
        "Precision": st.column_config.NumberColumn(
            "Precision (%)",
            format="%.2f",
        ),
        "Recall": st.column_config.NumberColumn(
            "Recall (%)",
            format="%.2f",
        ),
        "F1": st.column_config.NumberColumn(
            "F1 (%)",
            format="%.2f",
        ),
        "FPR": st.column_config.NumberColumn(
            "FPR (%)",
            format="%.2f",
        ),
        "Latency (ms/record)": st.column_config.NumberColumn(
            "Latency (ms/record)",
            format="%.6f",
        ),
    },
)

st.subheader("Classification Metrics")

st.bar_chart(
    results.set_index("Model")[["Precision", "Recall", "F1"]],
)

st.subheader("False Positive Rate")

st.bar_chart(
    results.set_index("Model")[["FPR"]],
)

st.subheader("Inference Latency")

st.bar_chart(
    results.set_index("Model")[["Latency (ms/record)"]],
)

st.subheader("Confusion Matrix")

selected_model = st.selectbox(
    "Select a model",
    options=results["Model"].tolist(),
)

selected_result = results.loc[results["Model"] == selected_model].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("True Negatives", int(selected_result["TN"]))
col2.metric("False Positives", int(selected_result["FP"]))
col3.metric("False Negatives", int(selected_result["FN"]))
col4.metric("True Positives", int(selected_result["TP"]))

st.caption(
    "Latency is measured per record during batch inference. "
    "Results depend on the execution environment."
)
