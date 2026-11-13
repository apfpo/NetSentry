import numpy as np
import pandas as pd

from src.models.isolation_forest import (
    anomaly_scores,
    select_threshold,
    train_isolation_forest,
)


def test_isolation_forest_training():
    dataframe = pd.DataFrame(
        {
            "Rate": [10, 12, 15, 18, 100, 120],
            "TCP": [1, 1, 1, 1, 0, 0],
            "Number": [10, 10, 10, 10, 100, 100],
            "attack_type": [
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "DDoS-SYN_Flood",
            ],
            "binary_label": [0, 0, 0, 0, 1, 1],
        }
    )

    model, feature_columns = train_isolation_forest(dataframe)

    scores = anomaly_scores(model, dataframe, feature_columns)

    assert feature_columns == ["Rate", "TCP"]
    assert len(scores) == len(dataframe)
    assert np.isfinite(scores).all()


def test_isolation_forest_uses_only_normal_training_data():
    normal = pd.DataFrame(
        {
            "Rate": [10, 12, 15, 18],
            "TCP": [1, 1, 1, 1],
            "binary_label": [0, 0, 0, 0],
        }
    )

    mixed = pd.concat(
        [
            normal,
            pd.DataFrame(
                {
                    "Rate": [100, 200],
                    "TCP": [0, 0],
                    "binary_label": [1, 1],
                }
            ),
        ],
        ignore_index=True,
    )

    normal_model, columns = train_isolation_forest(normal)
    mixed_model, _ = train_isolation_forest(mixed)

    normal_scores = anomaly_scores(normal_model, normal, columns)
    mixed_scores = anomaly_scores(mixed_model, normal, columns)

    np.testing.assert_allclose(normal_scores, mixed_scores)


def test_threshold_selection():
    labels = pd.Series([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_threshold(labels, scores)

    predictions = (scores >= threshold).astype(int)

    np.testing.assert_array_equal(
        predictions,
        labels.to_numpy(),
    )
