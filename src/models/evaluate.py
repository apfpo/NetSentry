from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

VALIDATION_FILE = Path("data/processed/splits/validation.csv")
MODEL_DIR = Path("artifacts/models")

MODELS = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Isolation Forest": "isolation_forest.joblib",
}


def predict(
    artifact: dict,
    dataframe: pd.DataFrame,
) -> np.ndarray:
    model = artifact["model"]
    features = dataframe[artifact["feature_columns"]]

    if "threshold" in artifact:
        scores = -model.score_samples(features)
        return (scores >= artifact["threshold"]).astype(int)

    return model.predict(features)


def evaluate_models() -> pd.DataFrame:
    validation = pd.read_csv(VALIDATION_FILE)
    actual = validation["binary_label"].to_numpy()

    results = []

    for name, filename in MODELS.items():
        artifact = joblib.load(MODEL_DIR / filename)

        predict(artifact, validation)

        measurements = []

        for _ in range(5):
            start = perf_counter()
            predictions = predict(artifact, validation)
            measurements.append(perf_counter() - start)

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predictions,
            labels=[0, 1],
        ).ravel()

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(actual, predictions),
                "Precision": precision_score(actual, predictions, zero_division=0),
                "Recall": recall_score(actual, predictions, zero_division=0),
                "F1": f1_score(actual, predictions, zero_division=0),
                "FPR": fp / (fp + tn),
                "Latency (ms/record)": (
                    np.median(measurements) * 1000 / len(validation)
                ),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )

    return pd.DataFrame(results)


def evaluate_test_sets() -> None:
    test_files = {
        "Known Attacks Test": Path("data/processed/splits/test.csv"),
        "Unseen Recon-PortScan": Path("data/processed/splits/unseen_test.csv"),
    }

    for dataset_name, file_path in test_files.items():
        dataframe = pd.read_csv(file_path)
        actual = dataframe["binary_label"].to_numpy()

        print(f"\n{'=' * 60}")
        print(dataset_name)
        print(f"Records: {len(dataframe):,}")

        for model_name, filename in MODELS.items():
            artifact = joblib.load(MODEL_DIR / filename)
            predictions = predict(artifact, dataframe)

            tn, fp, fn, tp = confusion_matrix(
                actual,
                predictions,
                labels=[0, 1],
            ).ravel()

            recall = recall_score(
                actual,
                predictions,
                zero_division=0,
            )

            print(f"\n{model_name}")
            print(f"Attack Recall: {recall:.4%}")
            print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

            if tn + fp > 0:
                print(f"FPR: {fp / (tn + fp):.4%}")
            else:
                print("FPR: N/A")


def main() -> None:
    results = evaluate_models()

    print("\nNetSentry Model Comparison — Validation\n")

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    evaluate_test_sets()


if __name__ == "__main__":
    main()
