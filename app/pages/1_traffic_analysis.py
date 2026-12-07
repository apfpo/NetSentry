from datetime import UTC, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.data.dataset_profile import profile_dataset
from src.data_loader import DataValidationError, load_csv
from src.models.predict import MODEL_FILES, load_model, predict_traffic

st.title("Traffic Analysis")
st.caption("Explore and validate IoT network traffic datasets.")

uploaded_file = st.file_uploader(
    "Upload a network traffic dataset",
    type=["csv"],
)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()

    if st.session_state.get("traffic_csv_bytes") != uploaded_bytes:
        st.session_state.traffic_csv_bytes = uploaded_bytes
        st.session_state.traffic_csv_name = uploaded_file.name

if "traffic_csv_bytes" not in st.session_state:
    st.info("Upload a CSV file to begin traffic analysis.")
    st.stop()

if uploaded_file is None:
    st.success(
        f"Using previously uploaded dataset: {st.session_state.traffic_csv_name}"
    )

    if st.button("Remove dataset"):
        del st.session_state["traffic_csv_bytes"]
        del st.session_state["traffic_csv_name"]
        st.rerun()

try:
    dataframe = load_csv(st.session_state.traffic_csv_bytes)
except DataValidationError as exc:
    st.error(f"Invalid dataset: {exc}")
    st.stop()

profile = profile_dataset(dataframe)

st.success("Dataset loaded successfully.")

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{profile.records:,}")
col2.metric("Features", profile.features)
col3.metric("Missing Values", f"{profile.missing_values:,}")
col4.metric("Duplicate Rows", f"{profile.duplicate_rows:,}")

st.divider()

if not profile.class_distribution.empty:
    st.subheader("Traffic Class Distribution")

    class_counts = profile.class_distribution.rename_axis("Traffic Class").reset_index(
        name="Records"
    )

    st.bar_chart(
        class_counts,
        x="Traffic Class",
        y="Records",
        horizontal=True,
    )

if not profile.binary_distribution.empty:
    st.subheader("Normal vs Anomalous Traffic")

    normal_count = int(profile.binary_distribution.get(0, 0))
    anomalous_count = int(profile.binary_distribution.get(1, 0))

    total = normal_count + anomalous_count

    normal_percent = normal_count / total * 100
    anomalous_percent = anomalous_count / total * 100

    col1, col2 = st.columns(2)

    col1.metric("Normal Traffic", f"{normal_percent:.1f}%")
    col2.metric("Anomalous Traffic", f"{anomalous_percent:.1f}%")

    binary_counts = pd.DataFrame(
        {
            "Traffic Type": ["Normal", "Anomalous"],
            "Records": [normal_count, anomalous_count],
        }
    )

    st.bar_chart(
        binary_counts,
        x="Traffic Type",
        y="Records",
    )

    if profile.conflicting_labels:
        st.error(f"Conflicting feature labels: {profile.conflicting_labels}")
    else:
        st.success("No conflicting binary labels detected.")

st.divider()

st.subheader("Dataset Preview")
st.dataframe(dataframe.head(100), width="stretch")

with st.expander("Feature Information"):
    feature_info = pd.DataFrame(
        {
            "Feature": dataframe.columns,
            "Data Type": dataframe.dtypes.astype(str).values,
            "Missing Values": dataframe.isna().sum().values,
        }
    )

    st.dataframe(feature_info, width="stretch")

st.divider()

st.subheader("ML Traffic Detection")

st.caption(
    "Classify network traffic as Normal or Anomalous "
    "using a trained machine learning model."
)

selected_model = st.selectbox(
    "Select detection model",
    options=list(MODEL_FILES.keys()),
)

if st.button("Run Detection", type="primary"):
    try:
        with st.spinner("Analyzing network traffic..."):
            artifact = load_model(selected_model)
            predictions = predict_traffic(dataframe, artifact)

    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Detection failed: {exc}")
    else:
        total_records = len(predictions)
        normal_count = int((predictions["prediction"] == 0).sum())
        anomaly_count = int((predictions["prediction"] == 1).sum())
        anomaly_rate = anomaly_count / total_records * 100 if total_records else 0

        if "monitoring_history" not in st.session_state:
            st.session_state.monitoring_history = []

        st.session_state.monitoring_history.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "model": selected_model,
                "total_records": total_records,
                "anomaly_count": anomaly_count,
            }
        )

        st.success("Traffic analysis completed.")

        col1, col2, col3 = st.columns(3)

        col1.metric("Normal Traffic", f"{normal_count:,}")
        col2.metric("Detected Anomalies", f"{anomaly_count:,}")
        col3.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")

        st.subheader("Detection Results")

        st.dataframe(
            predictions.head(100),
            width="stretch",
        )

        st.subheader("Prediction Distribution")

        counts = predictions["prediction_label"].value_counts()

        st.bar_chart(counts)

        st.divider()
        st.subheader("Prediction Evaluation")

        if "binary_label" in dataframe.columns:
            actual = pd.to_numeric(
                dataframe["binary_label"],
                errors="coerce",
            )

            if actual.notna().all() and actual.isin([0, 1]).all():
                actual = actual.astype(int)
                predicted = predictions["prediction"]

                comparison = pd.DataFrame(
                    {
                        "Traffic Type": ["Normal", "Anomalous"],
                        "Actual": [
                            int((actual == 0).sum()),
                            int((actual == 1).sum()),
                        ],
                        "Predicted": [
                            int((predicted == 0).sum()),
                            int((predicted == 1).sum()),
                        ],
                    }
                )

                st.subheader("Actual vs Predicted")

                st.bar_chart(
                    comparison,
                    x="Traffic Type",
                    y=["Actual", "Predicted"],
                )

                matrix = confusion_matrix(
                    actual,
                    predicted,
                    labels=[0, 1],
                )

                tn, fp, fn, tp = matrix.ravel()

                st.subheader("Confusion Matrix")

                figure = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=["Predicted Normal", "Predicted Anomalous"],
                        y=["Actual Normal", "Actual Anomalous"],
                        colorscale="Blues",
                        texttemplate="%{z}",
                        showscale=False,
                    )
                )

                figure.update_layout(
                    height=350,
                    xaxis_title="Predicted Label",
                    yaxis_title="Actual Label",
                    yaxis={"autorange": "reversed"},
                )

                st.plotly_chart(figure, width="stretch")

                recall = tp / (tp + fn) if tp + fn else None
                fpr = fp / (fp + tn) if fp + tn else None

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("True Positives", f"{tp:,}")
                col2.metric("False Positives", f"{fp:,}")
                col3.metric(
                    "Attack Recall",
                    f"{recall:.2%}" if recall is not None else "N/A",
                )
                col4.metric(
                    "False Positive Rate",
                    f"{fpr:.2%}" if fpr is not None else "N/A",
                )

                st.caption("Evaluation uses the binary_label column as ground truth.")
            else:
                st.warning(
                    "Ground-truth evaluation requires valid binary "
                    "labels containing only 0 and 1."
                )
        else:
            st.info(
                "No ground-truth labels found. Prediction results "
                "are available, but accuracy cannot be evaluated."
            )

        csv_data = predictions.to_csv(index=False)

        st.download_button(
            label="Download Predictions CSV",
            data=csv_data,
            file_name="netsentry_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )
