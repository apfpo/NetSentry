from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_FILE = Path("data/processed/splits/train.csv")
VALIDATION_FILE = Path("data/processed/splits/validation.csv")
MODEL_DIR = Path("artifacts/models")

TARGET_COLUMN = "binary_label"
LABEL_COLUMNS = ["attack_type", "binary_label"]
RANDOM_SEED = 42


def get_feature_columns(dataframe: pd.DataFrame) -> list[str]:
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError("Target column is missing.")

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in LABEL_COLUMNS + ["Number"]
    ]

    if not feature_columns:
        raise ValueError("No input features found.")

    features = dataframe[feature_columns]

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All input features must be numeric.")

    if not dataframe[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Binary labels must be 0 or 1.")

    if set(dataframe[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Training data must contain both binary classes.")

    return feature_columns


def train_logistic_regression(dataframe: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    feature_columns = get_feature_columns(dataframe)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    pipeline.fit(
        dataframe[feature_columns],
        dataframe[TARGET_COLUMN],
    )

    return pipeline, feature_columns


def train_random_forest(dataframe: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    feature_columns = get_feature_columns(dataframe)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(
        dataframe[feature_columns],
        dataframe[TARGET_COLUMN],
    )

    return pipeline, feature_columns


def evaluate_and_save(
    name: str,
    model: Pipeline,
    feature_columns: list[str],
    validation: pd.DataFrame,
    filename: str,
) -> None:
    predictions = model.predict(validation[feature_columns])

    print(f"\n{'=' * 60}")
    print(name)
    print(f"Validation records: {len(validation):,}")

    print("\nClassification report:")
    print(
        classification_report(
            validation[TARGET_COLUMN],
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomalous"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            validation[TARGET_COLUMN],
            predictions,
            labels=[0, 1],
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / filename

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "target_column": TARGET_COLUMN,
        },
        model_path,
    )

    print(f"Model saved to: {model_path}")


def main() -> None:
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print(f"Training records: {len(train):,}")
    print(f"Features: {len(get_feature_columns(train))}")

    models = [
        (
            "Logistic Regression",
            train_logistic_regression,
            "logistic_regression.joblib",
        ),
        (
            "Random Forest",
            train_random_forest,
            "random_forest.joblib",
        ),
    ]

    for name, train_function, filename in models:
        model, feature_columns = train_function(train)

        missing = set(feature_columns) - set(validation.columns)

        if missing:
            raise ValueError(f"Missing validation features: {sorted(missing)}")

        evaluate_and_save(
            name=name,
            model=model,
            feature_columns=feature_columns,
            validation=validation,
            filename=filename,
        )


if __name__ == "__main__":
    main()
