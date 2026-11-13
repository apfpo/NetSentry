from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = Path("data/processed/sample_dataset.csv")
OUTPUT_DIR = Path("data/processed/splits")

RANDOM_SEED = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

LABEL_COLUMNS = ["attack_type", "binary_label"]
UNSEEN_ATTACK = "Recon-PortScan"


def split_dataset(dataframe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    if not set(LABEL_COLUMNS).issubset(dataframe.columns):
        raise ValueError("Required label columns are missing.")

    feature_columns = [
        column for column in dataframe.columns if column not in LABEL_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No input features found.")

    conflicts = (
        dataframe.groupby(feature_columns, dropna=False)["binary_label"]
        .nunique()
        .gt(1)
        .sum()
    )

    if conflicts:
        raise ValueError("Conflicting binary labels detected.")

    dataframe = dataframe.drop_duplicates(subset=feature_columns).reset_index(drop=True)

    unseen = dataframe[dataframe["attack_type"] == UNSEEN_ATTACK].copy()

    known = dataframe[dataframe["attack_type"] != UNSEEN_ATTACK].copy()

    if unseen.empty:
        raise ValueError("Unseen attack class is missing.")

    train_val, test = train_test_split(
        known,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=known["attack_type"],
    )

    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    train, validation = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=RANDOM_SEED,
        stratify=train_val["attack_type"],
    )

    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "unseen_test": unseen.reset_index(drop=True),
    }


def main() -> None:
    dataframe = pd.read_csv(INPUT_FILE)
    original_count = len(dataframe)

    splits = split_dataset(dataframe)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Original records: {original_count:,}")

    for name, subset in splits.items():
        output_file = OUTPUT_DIR / f"{name}.csv"
        subset.to_csv(output_file, index=False)

        print(f"\n{name}: {len(subset):,} records")
        print(subset["attack_type"].value_counts().to_string())
        print(f"Saved to: {output_file}")

    total = sum(len(subset) for subset in splits.values())

    print(f"\nRemoved duplicates: {original_count - total:,}")
    print(f"Final records: {total:,}")


if __name__ == "__main__":
    main()
