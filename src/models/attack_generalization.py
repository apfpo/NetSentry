import pandas as pd
from sklearn.metrics import confusion_matrix

from src.models.train import (
    train_logistic_regression,
    train_random_forest,
)

TRAIN_FILE = "data/processed/splits/train.csv"
VALIDATION_FILE = "data/processed/splits/validation.csv"

ATTACK_CLASSES = [
    "DDoS-SYN_Flood",
    "DoS-TCP_Flood",
    "Mirai-greeth_flood",
]

EXCLUDED_FEATURES = ["Number"]


def main() -> None:
    train = pd.read_csv(TRAIN_FILE).drop(columns=EXCLUDED_FEATURES)
    validation = pd.read_csv(VALIDATION_FILE).drop(columns=EXCLUDED_FEATURES)

    models = {
        "Logistic Regression": train_logistic_regression,
        "Random Forest": train_random_forest,
    }

    for held_out_attack in ATTACK_CLASSES:
        training_data = train[train["attack_type"] != held_out_attack].copy()

        evaluation_data = validation[
            validation["attack_type"].isin(["BenignTraffic", held_out_attack])
        ].copy()

        print(f"\n{'=' * 60}")
        print(f"Held-out attack: {held_out_attack}")
        print(f"Training records: {len(training_data)}")
        print(f"Evaluation records: {len(evaluation_data)}")

        for model_name, train_function in models.items():
            model, features = train_function(training_data)

            predictions = model.predict(evaluation_data[features])

            tn, fp, fn, tp = confusion_matrix(
                evaluation_data["binary_label"],
                predictions,
                labels=[0, 1],
            ).ravel()

            attack_recall = tp / (tp + fn)
            false_positive_rate = fp / (fp + tn)

            print(f"\n{model_name}")
            print(f"Attack recall: {attack_recall:.4%}")
            print(f"False positive rate: {false_positive_rate:.4%}")
            print(f"TN={tn} FP={fp} FN={fn} TP={tp}")


if __name__ == "__main__":
    main()
