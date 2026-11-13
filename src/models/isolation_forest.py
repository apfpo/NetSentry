from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline

TRAIN_FILE = Path("data/processed/splits/train.csv")
VALIDATION_FILE = Path("data/processed/splits/validation.csv")
MODEL_FILE = Path("artifacts/models/isolation_forest.joblib")

LABEL_COLUMNS = ["attack_type", "binary_label"]
EXCLUDED_FEATURES = ["Number"]
RANDOM_SEED = 42


def train_isolation_forest(
    dataframe: pd.DataFrame,
) -> tuple[Pipeline, list[str]]:
    feature_columns = [
        column
        for column in dataframe.columns
        if column not in LABEL_COLUMNS + EXCLUDED_FEATURES
    ]

    if "binary_label" not in dataframe.columns:
        raise ValueError("Target column is missing.")

    if not feature_columns:
        raise ValueError("No input features found.")

    normal = dataframe[dataframe["binary_label"] == 0]

    if normal.empty:
        raise ValueError("No normal training records found.")

    features = normal[feature_columns]

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All input features must be numeric.")

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "detector",
                IsolationForest(
                    n_estimators=200,
                    max_samples="auto",
                    contamination="auto",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(features)

    return pipeline, feature_columns


def anomaly_scores(
    model: Pipeline,
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    return -model.score_samples(dataframe[feature_columns])


def select_threshold(
    labels: pd.Series,
    scores: np.ndarray,
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        labels,
        scores,
    )

    if len(thresholds) == 0:
        raise ValueError("No thresholds available.")

    denominator = precision[:-1] + recall[:-1]

    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    best_index = int(np.argmax(f1_scores))

    return float(thresholds[best_index])


def main() -> None:
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    model, feature_columns = train_isolation_forest(train)

    scores = anomaly_scores(
        model,
        validation,
        feature_columns,
    )

    threshold = select_threshold(
        validation["binary_label"],
        scores,
    )

    predictions = (scores >= threshold).astype(int)

    print("Isolation Forest")
    print(f"Training records: {len(train):,}")
    print(f"Normal training records: {(train['binary_label'] == 0).sum():,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Selected threshold: {threshold:.6f}")

    print("\nClassification report:")
    print(
        classification_report(
            validation["binary_label"],
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomalous"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            validation["binary_label"],
            predictions,
            labels=[0, 1],
        )
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "target_column": "binary_label",
            "threshold": threshold,
        },
        MODEL_FILE,
    )

    print(f"Model saved to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
