from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path("artifacts/models")
AUTOML_MODEL_FILE = Path("artifacts/automl/best_model.joblib")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Isolation Forest": "isolation_forest.joblib",
    "AutoML Selected": "best_model.joblib",
}


def load_model(model_name: str) -> dict:
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name == "AutoML Selected":
        model_path = AUTOML_MODEL_FILE
    else:
        model_path = MODEL_DIR / MODEL_FILES[model_name]

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)


def predict_traffic(dataframe: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    required_features = artifact["feature_columns"]

    if len(required_features) != len(set(required_features)):
        raise ValueError("Model contains duplicate feature names.")

    if dataframe.columns.has_duplicates:
        raise ValueError("CSV contains duplicate column names.")

    missing_features = [
        column for column in required_features if column not in dataframe.columns
    ]

    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    reserved_columns = {"prediction", "prediction_label"}

    if reserved_columns.intersection(dataframe.columns):
        raise ValueError("CSV contains reserved prediction columns.")

    features = dataframe[required_features].copy()

    try:
        features = features.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Input features must be numeric.") from exc

    values = features.to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("Input features contain infinite values.")

    if features.isna().all(axis=0).any():
        raise ValueError("An input feature contains only missing values.")

    model = artifact["model"]

    if "threshold" in artifact:
        scores = -model.score_samples(features)
        predictions = (scores >= artifact["threshold"]).astype(int)
    else:
        predictions = model.predict(features)

    result = dataframe.copy()
    result["prediction"] = predictions
    result["prediction_label"] = np.where(
        predictions == 1,
        "Anomalous",
        "Normal",
    )

    return result
