import numpy as np
import pytest

from src.models.automl import (
    ISOLATION_FOREST_PARAMETERS,
    SEARCH_SPACES,
    calculate_metrics,
    select_best_candidate,
    summarize_candidates,
)
from src.models.isolation_forest import select_threshold


def test_perfect_predictions():
    metrics = calculate_metrics([0, 0, 1, 1], [0, 0, 1, 1])

    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["fpr"] == 0.0


def test_false_positive_rate():
    metrics = calculate_metrics([0, 0, 1, 1], [1, 0, 0, 1])

    assert metrics["fpr"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1


def test_unseen_attack_without_normal_records():
    metrics = calculate_metrics([1, 1, 1], [1, 0, 1])

    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["fpr"] is None


def test_search_spaces():
    assert set(SEARCH_SPACES) == {
        "Logistic Regression",
        "Random Forest",
    }

    assert "detector__n_estimators" in ISOLATION_FOREST_PARAMETERS
    assert "detector__max_samples" in ISOLATION_FOREST_PARAMETERS


def test_selection_prefers_higher_f1():
    candidates = [
        {
            "candidate_id": "LR-B",
            "model_name": "Logistic Regression",
            "variant": "Baseline",
            "validation_f1": 0.90,
            "validation_fpr": 0.01,
        },
        {
            "candidate_id": "IF-01",
            "model_name": "Isolation Forest",
            "variant": "Optimized",
            "validation_f1": 0.95,
            "validation_fpr": 0.10,
        },
    ]

    winner = select_best_candidate(candidates)

    assert winner["candidate_id"] == "IF-01"


def test_selection_prefers_lower_fpr_on_tie():
    candidates = [
        {
            "candidate_id": "LR-B",
            "model_name": "Logistic Regression",
            "variant": "Baseline",
            "validation_f1": 0.95,
            "validation_fpr": 0.10,
        },
        {
            "candidate_id": "IF-02",
            "model_name": "Isolation Forest",
            "variant": "Optimized",
            "validation_f1": 0.95,
            "validation_fpr": 0.02,
        },
    ]

    winner = select_best_candidate(candidates)

    assert winner["candidate_id"] == "IF-02"


def test_selection_prefers_baseline_on_tie():
    candidates = [
        {
            "candidate_id": "RF-O",
            "model_name": "Random Forest",
            "variant": "Optimized",
            "validation_f1": 1.0,
            "validation_fpr": 0.0,
        },
        {
            "candidate_id": "LR-B",
            "model_name": "Logistic Regression",
            "variant": "Baseline",
            "validation_f1": 1.0,
            "validation_fpr": 0.0,
        },
    ]

    winner = select_best_candidate(candidates)

    assert winner["candidate_id"] == "LR-B"


def test_selection_rejects_empty_candidates():
    with pytest.raises(ValueError, match="No AutoML candidates"):
        select_best_candidate([])


def test_summary_keeps_best_candidate_per_variant():
    candidates = [
        {
            "candidate_id": "IF-B",
            "model_name": "Isolation Forest",
            "variant": "Baseline",
            "validation_f1": 0.93,
            "validation_fpr": 0.20,
        },
        {
            "candidate_id": "IF-01",
            "model_name": "Isolation Forest",
            "variant": "Optimized",
            "validation_f1": 0.94,
            "validation_fpr": 0.15,
        },
        {
            "candidate_id": "IF-02",
            "model_name": "Isolation Forest",
            "variant": "Optimized",
            "validation_f1": 0.96,
            "validation_fpr": 0.18,
        },
    ]

    summary = summarize_candidates(candidates)

    assert [item["candidate_id"] for item in summary] == [
        "IF-B",
        "IF-02",
    ]


def test_threshold_separates_anomaly_scores():
    labels = [0, 0, 1, 1]
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_threshold(labels, scores)
    predictions = (scores >= threshold).astype(int)

    assert predictions.tolist() == labels
