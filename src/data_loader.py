from io import BytesIO

import pandas as pd


class DataValidationError(ValueError):
    """Raised when an uploaded dataset is invalid."""


def load_csv(file_content: bytes) -> pd.DataFrame:
    """Load and validate uploaded CSV data."""
    try:
        dataframe = pd.read_csv(BytesIO(file_content))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeError,
        ValueError,
    ) as exc:
        raise DataValidationError("Unable to read the CSV file.") from exc

    if dataframe.empty:
        raise DataValidationError("The CSV contains no data rows.")

    if any(
        not str(column).strip() or str(column).startswith("Unnamed:")
        for column in dataframe.columns
    ):
        raise DataValidationError("The CSV contains unnamed columns.")

    return dataframe
