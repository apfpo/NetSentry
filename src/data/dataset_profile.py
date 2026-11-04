from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetProfile:
    records: int
    features: int
    missing_values: int
    duplicate_rows: int
    conflicting_labels: int
    class_distribution: pd.Series
    binary_distribution: pd.Series


def profile_dataset(dataframe: pd.DataFrame) -> DatasetProfile:
    label_columns = {"attack_type", "binary_label"}

    features = dataframe.drop(
        columns=list(label_columns),
        errors="ignore",
    )

    duplicate_rows = int(features.duplicated().sum())
    conflicting_labels = 0

    if "binary_label" in dataframe.columns:
        conflicting_labels = int(
            dataframe.groupby(
                list(features.columns),
                dropna=False,
            )["binary_label"]
            .nunique()
            .gt(1)
            .sum()
        )

    class_distribution = (
        dataframe["attack_type"].value_counts()
        if "attack_type" in dataframe.columns
        else pd.Series(dtype="int64")
    )

    binary_distribution = (
        dataframe["binary_label"].value_counts()
        if "binary_label" in dataframe.columns
        else pd.Series(dtype="int64")
    )

    return DatasetProfile(
        records=len(dataframe),
        features=len(features.columns),
        missing_values=int(features.isna().sum().sum()),
        duplicate_rows=duplicate_rows,
        conflicting_labels=conflicting_labels,
        class_distribution=class_distribution,
        binary_distribution=binary_distribution,
    )
