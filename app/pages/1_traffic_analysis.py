import streamlit as st

st.title("Traffic Analysis")
st.caption("Upload and analyze IoT network traffic data.")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
)

if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")
    st.info("CSV processing and ML inference will be added soon.")
else:
    st.info("Upload a CSV file to begin.")
