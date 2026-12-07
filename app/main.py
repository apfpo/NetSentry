import streamlit as st

st.set_page_config(
    page_title="NetSentry | Dashboard",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPOSITORY_URL = "https://github.com/apfpo/NetSentry"
SAMPLE_URL = "https://github.com/apfpo/NetSentry/blob/main/samples/sample_dataset.csv"

st.title("NetSentry")
st.caption("IoT Network Intrusion & Anomaly Detection System")

st.write(
    "A cloud-deployed machine learning application for analyzing "
    "IoT network traffic, detecting anomalies, and comparing "
    "supervised and unsupervised detection models."
)

st.divider()

st.subheader("Session Overview")

history = st.session_state.get("monitoring_history", [])

analyses = len(history)
total_records = sum(item["total_records"] for item in history)
anomalies = sum(item["anomaly_count"] for item in history)
normal_records = total_records - anomalies

col1, col2, col3, col4 = st.columns(4)

col1.metric("Analyses Run", f"{analyses:,}")
col2.metric("Records Analyzed", f"{total_records:,}")
col3.metric("Normal Predictions", f"{normal_records:,}")
col4.metric("Anomalies Detected", f"{anomalies:,}")

st.caption(
    "Statistics reflect analyses performed during the current "
    "Streamlit session and are not persistent across sessions."
)

st.divider()

st.subheader("Explore NetSentry")

analysis_col, comparison_col, monitoring_col = st.columns(3)

with analysis_col:
    with st.container(border=True):
        st.markdown("#### :material/upload_file: Traffic Analysis")
        st.write(
            "Upload a network traffic dataset, explore its "
            "properties, and detect suspicious activity."
        )
        st.page_link(
            "pages/1_traffic_analysis.py",
            label="Open Traffic Analysis",
            icon=":material/arrow_forward:",
            use_container_width=True,
        )

with comparison_col:
    with st.container(border=True):
        st.markdown("#### :material/analytics: Model Comparison")
        st.write(
            "Compare model performance on known and previously "
            "unseen attacks using evaluation metrics."
        )
        st.page_link(
            "pages/2_model_comparison.py",
            label="Open Model Comparison",
            icon=":material/arrow_forward:",
            use_container_width=True,
        )

with monitoring_col:
    with st.container(border=True):
        st.markdown("#### :material/monitoring: Monitoring")
        st.write(
            "Review session-level detection activity and "
            "access Azure infrastructure monitoring."
        )
        st.page_link(
            "pages/3_monitoring.py",
            label="Open Monitoring",
            icon=":material/arrow_forward:",
            use_container_width=True,
        )

st.divider()

st.subheader("Getting Started")

st.write(
    "You can try NetSentry using the sample CICIoT2023 "
    "network traffic dataset included in the repository."
)

step_col, sample_col = st.columns([3, 2])

with step_col:
    st.markdown(
        "1. Download `sample_dataset.csv` from GitHub.\n"
        "2. Open **Traffic Analysis**.\n"
        "3. Upload the downloaded CSV file.\n"
        "4. Select an ML detection model.\n"
        "5. Click **Run Detection**.\n"
        "6. Review predictions, evaluation metrics, and "
        "the confusion matrix."
    )

with sample_col:
    with st.container(border=True):
        st.markdown("#### :material/dataset: Sample Dataset")
        st.link_button(
            "View Sample CSV on GitHub",
            SAMPLE_URL,
            icon=":material/download:",
            use_container_width=True,
        )

st.divider()

st.subheader("Machine Learning Models")

st.write(
    "NetSentry supports three machine learning algorithms "
    "and an automatically selected AutoML candidate."
)

model_col1, model_col2 = st.columns(2)

with model_col1:
    with st.container(border=True):
        st.markdown("**Logistic Regression**")
        st.caption("Supervised binary classification")

    with st.container(border=True):
        st.markdown("**Random Forest**")
        st.caption("Supervised ensemble classification")

with model_col2:
    with st.container(border=True):
        st.markdown("**Isolation Forest**")
        st.caption("Unsupervised anomaly detection")

    with st.container(border=True):
        st.markdown("**AutoML Selected**")
        st.caption(
            "Best candidate selected using validation "
            "F1-score and predefined tie-breaking rules"
        )

st.divider()

st.link_button(
    "View GitHub Repository",
    REPOSITORY_URL,
    icon=":material/code:",
)
