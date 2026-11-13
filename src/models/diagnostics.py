import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from src.models.train import (
    train_logistic_regression,
    train_random_forest,
)

TRAIN_FILE = "data/processed/splits/train.csv"
VALIDATION_FILE = "data/processed/splits/validation.csv"

EXCLUDED_FEATURES = ["Number"]
REMOVAL_COUNTS = [0, 3, 5, 10, 15]


def main() -> None:
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    train = train.drop(columns=EXCLUDED_FEATURES)
    validation = validation.drop(columns=EXCLUDED_FEATURES)

    forest, features = train_random_forest(train)

    importance = pd.Series(
        forest.named_steps["classifier"].feature_importances_,
        index=features,
    ).sort_values(ascending=False)

    ranked_features = importance.index.tolist()

    print("Feature ablation experiments")
    print(f"Excluded initially: {EXCLUDED_FEATURES}")

    for count in REMOVAL_COUNTS:
        excluded = ranked_features[:count]

        train_data = train.drop(columns=excluded)
        validation_data = validation.drop(columns=excluded)

        print(f"\n{'=' * 60}")
        print(f"Removed top features: {count}")
        print(f"Excluded: {excluded}")

        models = {
            "Logistic Regression": train_logistic_regression,
            "Random Forest": train_random_forest,
        }

        for name, train_function in models.items():
            model, columns = train_function(train_data)

            predictions = model.predict(validation_data[columns])
            actual = validation_data["binary_label"]

            accuracy = accuracy_score(actual, predictions)
            f1 = f1_score(actual, predictions, zero_division=0)

            print(f"\n{name}")
            print(f"Remaining features: {len(columns)}")
            print(f"Accuracy: {accuracy:.6f}")
            print(f"F1-score: {f1:.6f}")
            print(
                confusion_matrix(
                    actual,
                    predictions,
                    labels=[0, 1],
                )
            )


if __name__ == "__main__":
    main()
