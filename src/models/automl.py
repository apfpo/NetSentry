import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    ParameterSampler,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

from src.models.isolation_forest import anomaly_scores, select_threshold
from src.models.train import RANDOM_SEED, TARGET_COLUMN, get_feature_columns

DATA_DIR = Path("data/processed/splits")
MODEL_DIR = Path("artifacts/models")
OUTPUT_DIR = Path("artifacts/automl")

SEARCH_SPACES = {
    "Logistic Regression": {
        "filename": "logistic_regression.joblib",
        "prefix": "LR",
        "parameters": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
    },
    "Random Forest": {
        "filename": "random_forest.joblib",
        "prefix": "RF",
        "parameters": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [10, 15, None],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
    },
}

ISOLATION_FOREST_PARAMETERS = {
    "detector__n_estimators": [100, 200, 300],
    "detector__max_samples": [128, 256, 512],
    "detector__max_features": [0.75, 1.0],
}

EVALUATION_FILES = {
    "Known Test": DATA_DIR / "test.csv",
    "Unseen Recon-PortScan": DATA_DIR / "unseen_test.csv",
}


def calculate_metrics(actual, predicted) -> dict:
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    )

    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "fpr": fp / (fp + tn) if fp + tn else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def tune_model(model, parameters, features, labels):
    search = RandomizedSearchCV(
        estimator=clone(model),
        param_distributions=parameters,
        n_iter=6,
        scoring="f1",
        cv=StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_SEED,
        ),
        random_state=RANDOM_SEED,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )

    start = perf_counter()
    search.fit(features, labels)
    duration = perf_counter() - start

    return search, duration


def predict_candidate(candidate, dataframe, feature_columns):
    model = candidate["estimator"]

    if candidate["threshold"] is not None:
        scores = anomaly_scores(model, dataframe, feature_columns)
        return (scores >= candidate["threshold"]).astype(int)

    return model.predict(dataframe[feature_columns])


def evaluate_candidate(candidate, dataframe, feature_columns):
    predictions = predict_candidate(candidate, dataframe, feature_columns)

    return calculate_metrics(
        dataframe[TARGET_COLUMN],
        predictions,
    )


def select_best_candidate(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError("No AutoML candidates available.")

    return max(
        candidates,
        key=lambda candidate: (
            candidate["validation_f1"],
            -(
                candidate["validation_fpr"]
                if candidate["validation_fpr"] is not None
                else 1.0
            ),
            candidate["variant"] == "Baseline",
        ),
    )


def create_candidate(
    candidate_id,
    model_name,
    variant,
    estimator,
    selection,
    feature_columns,
    threshold=None,
    parameters=None,
):
    candidate = {
        "candidate_id": candidate_id,
        "model_name": model_name,
        "variant": variant,
        "estimator": estimator,
        "threshold": threshold,
        "parameters": parameters or {},
    }

    metrics = evaluate_candidate(candidate, selection, feature_columns)

    candidate["validation_f1"] = metrics["f1"]
    candidate["validation_fpr"] = metrics["fpr"]
    candidate["validation_recall"] = metrics["recall"]

    return candidate


def tune_isolation_forest(
    baseline_model,
    normal_train,
    calibration,
    selection,
    feature_columns,
):
    start = perf_counter()
    candidates = []

    baseline_threshold = select_threshold(
        calibration[TARGET_COLUMN],
        anomaly_scores(baseline_model, calibration, feature_columns),
    )

    candidates.append(
        create_candidate(
            candidate_id="IF-B",
            model_name="Isolation Forest",
            variant="Baseline",
            estimator=baseline_model,
            threshold=baseline_threshold,
            parameters={},
            selection=selection,
            feature_columns=feature_columns,
        )
    )

    configurations = list(
        ParameterSampler(
            ISOLATION_FOREST_PARAMETERS,
            n_iter=6,
            random_state=RANDOM_SEED,
        )
    )

    for index, parameters in enumerate(configurations, start=1):
        model = clone(baseline_model)
        model.set_params(**parameters)
        model.fit(normal_train[feature_columns])

        scores = anomaly_scores(model, calibration, feature_columns)
        threshold = select_threshold(calibration[TARGET_COLUMN], scores)

        candidates.append(
            create_candidate(
                candidate_id=f"IF-{index:02d}",
                model_name="Isolation Forest",
                variant="Optimized",
                estimator=model,
                threshold=threshold,
                parameters=parameters,
                selection=selection,
                feature_columns=feature_columns,
            )
        )

    best_candidate = select_best_candidate(candidates)

    search_info = {
        "best_candidate_id": best_candidate["candidate_id"],
        "best_parameters": best_candidate["parameters"],
        "best_validation_f1": best_candidate["validation_f1"],
        "best_validation_fpr": best_candidate["validation_fpr"],
        "best_threshold": best_candidate["threshold"],
        "search_duration_seconds": perf_counter() - start,
        "optimized_candidates": len(configurations),
        "calibration_records": len(calibration),
        "selection_records": len(selection),
    }

    return candidates, search_info


def summarize_candidates(candidates: list[dict]) -> list[dict]:
    summary = []

    for model_name in (
        "Logistic Regression",
        "Random Forest",
        "Isolation Forest",
    ):
        model_candidates = [
            candidate
            for candidate in candidates
            if candidate["model_name"] == model_name
        ]

        for variant in ("Baseline", "Optimized"):
            matching = [
                candidate
                for candidate in model_candidates
                if candidate["variant"] == variant
            ]

            if matching:
                summary.append(select_best_candidate(matching))

    return summary


def run_experiment() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")
    feature_columns = get_feature_columns(train)

    calibration, selection = train_test_split(
        validation,
        test_size=0.5,
        stratify=validation[TARGET_COLUMN],
        random_state=RANDOM_SEED,
    )

    evaluation_sets = {
        "Selection": selection,
        **{name: pd.read_csv(path) for name, path in EVALUATION_FILES.items()},
    }

    for dataset_name, dataframe in {
        "Calibration": calibration,
        **evaluation_sets,
    }.items():
        missing = set(feature_columns) - set(dataframe.columns)

        if missing:
            raise ValueError(f"Missing features in {dataset_name}: {sorted(missing)}")

    candidates = []
    searches = {}

    for name, configuration in SEARCH_SPACES.items():
        artifact = joblib.load(MODEL_DIR / configuration["filename"])

        if artifact["feature_columns"] != feature_columns:
            raise ValueError(f"Feature mismatch for {name}.")

        search, duration = tune_model(
            model=artifact["model"],
            parameters=configuration["parameters"],
            features=train[feature_columns],
            labels=train[TARGET_COLUMN],
        )

        searches[name] = {
            "best_parameters": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "search_duration_seconds": duration,
            "candidates": len(search.cv_results_["params"]),
            "cv_folds": 3,
        }

        for candidate_id, variant, model, parameters in (
            (
                f"{configuration['prefix']}-B",
                "Baseline",
                artifact["model"],
                {},
            ),
            (
                f"{configuration['prefix']}-O",
                "Optimized",
                search.best_estimator_,
                search.best_params_,
            ),
        ):
            candidates.append(
                create_candidate(
                    candidate_id=candidate_id,
                    model_name=name,
                    variant=variant,
                    estimator=model,
                    parameters=parameters,
                    selection=selection,
                    feature_columns=feature_columns,
                )
            )

    isolation_artifact = joblib.load(MODEL_DIR / "isolation_forest.joblib")

    if isolation_artifact["feature_columns"] != feature_columns:
        raise ValueError("Feature mismatch for Isolation Forest.")

    normal_train = train[train[TARGET_COLUMN] == 0]

    isolation_candidates, isolation_search = tune_isolation_forest(
        baseline_model=isolation_artifact["model"],
        normal_train=normal_train,
        calibration=calibration,
        selection=selection,
        feature_columns=feature_columns,
    )

    candidates.extend(isolation_candidates)
    searches["Isolation Forest"] = isolation_search

    winner = select_best_candidate(candidates)
    results = []

    for candidate in candidates:
        for dataset_name, dataframe in evaluation_sets.items():
            metrics = evaluate_candidate(
                candidate,
                dataframe,
                feature_columns,
            )

            results.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "model": candidate["model_name"],
                    "variant": candidate["variant"],
                    "dataset": dataset_name,
                    "records": len(dataframe),
                    "parameters": json.dumps(
                        candidate["parameters"],
                        sort_keys=True,
                        default=str,
                    ),
                    "threshold": candidate["threshold"],
                    **metrics,
                }
            )

    result_frame = pd.DataFrame(results)

    summary_candidates = summarize_candidates(candidates)
    summary_ids = {candidate["candidate_id"] for candidate in summary_candidates}

    summary_frame = result_frame[result_frame["candidate_id"].isin(summary_ids)].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_artifact = {
        "model": winner["estimator"],
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
        "model_name": winner["model_name"],
        "variant": winner["variant"],
        "candidate_id": winner["candidate_id"],
        "validation_f1": winner["validation_f1"],
    }

    if winner["threshold"] is not None:
        selected_artifact["threshold"] = winner["threshold"]

    joblib.dump(selected_artifact, OUTPUT_DIR / "best_model.joblib")

    selection_info = {
        "candidate_id": winner["candidate_id"],
        "model_name": winner["model_name"],
        "variant": winner["variant"],
        "parameters": winner["parameters"],
        "validation_f1": winner["validation_f1"],
        "validation_fpr": winner["validation_fpr"],
        "validation_recall": winner["validation_recall"],
        "threshold": winner["threshold"],
        "selection_metric": "validation_f1",
        "tie_breaker": "lower_fpr_then_baseline_then_model_order",
        "random_seed": RANDOM_SEED,
    }

    result_frame.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False,
    )

    summary_frame.to_csv(
        OUTPUT_DIR / "comparison_summary.csv",
        index=False,
    )

    with (OUTPUT_DIR / "search_results.json").open("w", encoding="utf-8") as file:
        json.dump(searches, file, indent=2, default=str)

    with (OUTPUT_DIR / "selection.json").open("w", encoding="utf-8") as file:
        json.dump(selection_info, file, indent=2, default=str)

    print("\nAutoML Model Comparison")
    print(
        summary_frame[
            [
                "candidate_id",
                "model",
                "variant",
                "dataset",
                "f1",
                "recall",
                "fpr",
                "fp",
                "fn",
            ]
        ].to_string(index=False)
    )

    print("\nSelected Model")
    print(f"Candidate: {winner['candidate_id']}")
    print(f"Model: {winner['model_name']}")
    print(f"Variant: {winner['variant']}")
    print(f"Validation F1: {winner['validation_f1']:.6f}")
    print(f"Validation FPR: {winner['validation_fpr']:.6f}")
    print(f"Threshold: {winner['threshold']}")
    print(f"Artifact: {OUTPUT_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    run_experiment()
