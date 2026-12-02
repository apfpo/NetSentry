import pandas as pd
import streamlit as st

st.title("Monitoring")
st.caption("Monitor ML inference activity and network anomaly statistics.")

if "monitoring_history" not in st.session_state:
    st.session_state.monitoring_history = []

history = st.session_state.monitoring_history

st.subheader("Inference Overview")

if not history:
    st.info(
        "No inference activity recorded in this session. "
        "Run traffic analysis to populate monitoring statistics."
    )
else:
    total_analyses = len(history)
    total_records = sum(item["total_records"] for item in history)
    total_anomalies = sum(item["anomaly_count"] for item in history)
    anomaly_rate = total_anomalies / total_records * 100 if total_records else 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Analyses", total_analyses)
    col2.metric("Network Records", f"{total_records:,}")
    col3.metric("Detected Anomalies", f"{total_anomalies:,}")
    col4.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")

    st.subheader("Anomaly Detection History")

    history_df = pd.DataFrame(history)

    history_df["timestamp"] = pd.to_datetime(history_df["timestamp"])

    st.line_chart(
        history_df.set_index("timestamp")[["anomaly_count"]],
        y_label="Detected anomalies",
    )

    st.subheader("Inference by Model")

    model_counts = history_df["model"].value_counts()

    st.bar_chart(
        model_counts,
        x_label="Model",
        y_label="Analyses",
    )

    st.subheader("Recent Analyses")

    display_df = history_df[
        ["timestamp", "model", "total_records", "anomaly_count"]
    ].copy()

    display_df["anomaly_rate"] = (
        display_df["anomaly_count"]
        / display_df["total_records"].replace(0, float("nan"))
        * 100
    ).fillna(0)

    display_df = display_df.rename(
        columns={
            "timestamp": "Timestamp",
            "model": "Model",
            "total_records": "Records",
            "anomaly_count": "Anomalies",
            "anomaly_rate": "Anomaly Rate (%)",
        }
    )

    st.dataframe(
        display_df.sort_values("Timestamp", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

st.divider()

st.subheader("Infrastructure Monitoring")

st.write(
    "Infrastructure metrics, including CPU, memory, HTTP requests "
    "and replica count, are available in Azure Monitor."
)

st.link_button(
    "Open Azure Monitoring",
    "https://portal.azure.com/#browse/Microsoft.Portal%2Fdashboards",
)
