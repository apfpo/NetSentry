from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RESULTS_FILE = Path("app/data/model_comparison.csv")

REQUIRED_COLUMNS = {
    "candidate_id",
    "model",
    "variant",
    "dataset",
    "records",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "tn",
    "fp",
    "fn",
    "tp",
}

st.title("Model Comparison")
st.caption("Compare IoT network anomaly detection models.")

st.info(
    "Results are precomputed from the AutoML experiment. "
    "Model selection uses the Selection dataset. "
    "Known Test and Unseen Recon-PortScan are used for final evaluation."
)

if not RESULTS_FILE.is_file():
    st.warning("Model comparison results are not available.")
    st.code(str(RESULTS_FILE))
    st.stop()

try:
    results = pd.read_csv(RESULTS_FILE)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Cannot load model comparison results: {exc}")
    st.stop()

missing_columns = REQUIRED_COLUMNS - set(results.columns)

if missing_columns:
    st.error(f"Missing result columns: {sorted(missing_columns)}")
    st.stop()

datasets = results["dataset"].dropna().unique().tolist()

selected_dataset = st.selectbox(
    "Evaluation dataset",
    options=datasets,
    help="Select which dataset to use for comparing model performance.",
)

filtered = results.loc[results["dataset"] == selected_dataset].copy()

filtered["Model"] = (
    filtered["model"]
    + " ("
    + filtered["variant"]
    + ", "
    + filtered["candidate_id"]
    + ")"
)

st.subheader("Performance Overview")

display_results = filtered[
    [
        "Model",
        "records",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
    ]
].copy()

percentage_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
]

display_results[percentage_columns] = display_results[percentage_columns] * 100

display_results = display_results.rename(
    columns={
        "records": "Records",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "fpr": "FPR",
    }
)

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
    },
)

st.subheader("Classification Metrics")

chart_data = filtered.copy()
chart_data["score_label"] = chart_data["candidate_id"]

figure = go.Figure()

for metric, label, color in [
    ("precision", "Precision", "#60A5FA"),
    ("recall", "Recall", "#34D399"),
    ("f1", "F1-score", "#FBBF24"),
]:
    figure.add_trace(
        go.Bar(
            name=label,
            y=chart_data["score_label"],
            x=chart_data[metric] * 100,
            orientation="h",
            marker_color=color,
            customdata=chart_data["Model"],
            hovertemplate=("%{customdata}<br>" + label + ": %{x:.2f}%<extra></extra>"),
        )
    )

figure.update_layout(
    barmode="group",
    height=420,
    margin=dict(l=20, r=20, t=15, b=30),
    xaxis=dict(
        title="Score (%)",
        range=[0, 105],
        ticksuffix="%",
    ),
    yaxis=dict(
        title=None,
        autorange="reversed",
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
    ),
    hovermode="closest",
)

st.plotly_chart(
    figure,
    width="stretch",
)

st.caption(
    "LR = Logistic Regression, RF = Random Forest, "
    "IF = Isolation Forest. "
    "B = Baseline, O = Optimized."
)

st.subheader("False Positive Rate")

fpr_data = filtered.dropna(subset=["fpr"]).copy()

if not fpr_data.empty:
    fpr_figure = go.Figure(
        go.Bar(
            x=fpr_data["fpr"] * 100,
            y=fpr_data["candidate_id"],
            orientation="h",
            marker_color="#F87171",
            customdata=fpr_data["Model"],
            text=[f"{value:.2%}" for value in fpr_data["fpr"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{customdata}<br>False Positive Rate: %{x:.2f}%<extra></extra>"
            ),
        )
    )

    fpr_figure.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=15, b=30),
        xaxis=dict(
            title="False Positive Rate (%)",
            range=[0, 105],
            ticksuffix="%",
        ),
        yaxis=dict(
            title=None,
            autorange="reversed",
        ),
    )

    st.plotly_chart(
        fpr_figure,
        width="stretch",
    )

    st.caption(
        "Lower FPR means fewer normal traffic records "
        "are incorrectly flagged as anomalous."
    )
else:
    st.info(
        "False Positive Rate is unavailable because "
        "this dataset contains no normal traffic records."
    )

st.subheader("Confusion Matrix")

selected_model = st.selectbox(
    "Select a model",
    options=filtered["Model"].tolist(),
)

selected_result = filtered.loc[filtered["Model"] == selected_model].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("True Negatives", int(selected_result["tn"]))
col2.metric("False Positives", int(selected_result["fp"]))
col3.metric("False Negatives", int(selected_result["fn"]))
col4.metric("True Positives", int(selected_result["tp"]))

confusion = pd.DataFrame(
    [
        [
            int(selected_result["tn"]),
            int(selected_result["fp"]),
        ],
        [
            int(selected_result["fn"]),
            int(selected_result["tp"]),
        ],
    ],
    index=["Actual Normal", "Actual Anomalous"],
    columns=["Predicted Normal", "Predicted Anomalous"],
)

st.dataframe(
    confusion,
    width="stretch",
)

st.caption(
    "Metrics were calculated during the AutoML experiment "
    "and saved before deployment. "
    "They are not recalculated from uploaded traffic."
)
