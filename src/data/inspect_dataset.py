from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/raw")
PREVIEW_ROWS = 1000


def inspect_dataset() -> None:
    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return

    reference_columns = None

    for file_path in csv_files:
        print(f"\n{'=' * 60}")
        print(f"File: {file_path.relative_to(DATA_DIR)}")

        try:
            df = pd.read_csv(file_path, nrows=PREVIEW_ROWS)
        except (
            OSError,
            UnicodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:
            print(f"Error reading CSV: {exc}")
            continue

        print(f"Preview rows: {len(df)}")
        print(f"Feature count: {len(df.columns)}")
        print(f"Missing values: {df.isna().sum().sum()}")

        label_columns = [
            column for column in df.columns if column.strip().lower() == "label"
        ]

        if label_columns:
            label_column = label_columns[0]
            print("Labels:")
            print(df[label_column].value_counts().to_string())
        else:
            print("No label column found.")

        current_columns = list(df.columns)

        if reference_columns is None:
            reference_columns = current_columns
            print("Reference schema established.")
            continue

        if current_columns == reference_columns:
            print("Schema: MATCH")
        else:
            missing = set(reference_columns) - set(current_columns)
            extra = set(current_columns) - set(reference_columns)

            print("Schema: MISMATCH")
            print(f"Missing columns: {sorted(missing)}")
            print(f"Extra columns: {sorted(extra)}")

            if not missing and not extra:
                print("Column order differs.")


if __name__ == "__main__":
    inspect_dataset()
