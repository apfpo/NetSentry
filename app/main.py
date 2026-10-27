import streamlit as st

st.set_page_config(
    page_title="NetSentry | Dashboard",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("NetSentry")
st.caption("IoT Network Intrusion & Anomaly Detection System")

st.divider()

st.subheader("Network Security Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Predictions", 0)
col2.metric("Normal Traffic", 0)
col3.metric("Detected Anomalies", 0)
col4.metric("Avg. Inference Latency", "N/A")

st.divider()

st.subheader("Welcome to NetSentry")

st.write(
    "NetSentry is a machine learning-based application "
    "for detecting network intrusions and anomalous "
    "traffic in IoT environments."
)

st.info(
    "The dashboard will display real prediction statistics "
    "once the machine learning models are integrated."
)
