import streamlit as st

from src.data_loader import DataValidationError, load_csv

st.title("Traffic Analysis")
st.caption("Upload and inspect IoT network traffic data.")

uploaded_file = st.file_uploader(
    "Upload a network traffic dataset",
    type=["csv"],
    help="Select a CSV file containing network traffic features.",
)

if uploaded_file is not None:
    try:
        dataframe = load_csv(uploaded_file.getvalue())
    except DataValidationError as exc:
        st.error(f"Invalid dataset: {exc}")
    else:
        st.success("Dataset loaded successfully.")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", f"{len(dataframe):,}")
        col2.metric("Features", len(dataframe.columns))
        col3.metric(
            "Missing Values",
            f"{dataframe.isna().sum().sum():,}",
        )

        st.subheader("Dataset Preview")
        st.dataframe(dataframe.head(100), width="stretch")

        with st.expander("Column Information"):
            st.dataframe(
                {
                    "Column": dataframe.columns,
                    "Data Type": dataframe.dtypes.astype(str).values,
                    "Missing Values": dataframe.isna().sum().values,
                },
                width="stretch",
            )

        st.info("ML predictions will be available after model integration.")
else:
    st.info("Upload a CSV file to begin.")
