import numpy as np
import pandas as pd
import pytest

from src.models.predict import predict_traffic


class TestClassifier:
    def predict(self, features):
        return (features["Rate"] > 50).astype(int).to_numpy()


class TestAnomalyDetector:
    def score_samples(self, features):
        return -features["Rate"].to_numpy(dtype=float) / 100


@pytest.fixture
def traffic_data():
    return pd.DataFrame(
        {
            "TCP": [1, 0],
            "Rate": [10, 100],
            "Number": [10, 100],
            "binary_label": [0, 1],
        }
    )


def test_supervised_predictions(traffic_data):
    artifact = {
        "model": TestClassifier(),
        "feature_columns": ["Rate", "TCP"],
    }

    result = predict_traffic(traffic_data, artifact)

    assert result["prediction"].tolist() == [0, 1]
    assert result["prediction_label"].tolist() == [
        "Normal",
        "Anomalous",
    ]
    assert "binary_label" in result.columns


def test_isolation_forest_threshold(traffic_data):
    artifact = {
        "model": TestAnomalyDetector(),
        "feature_columns": ["Rate", "TCP"],
        "threshold": 0.5,
    }

    result = predict_traffic(traffic_data, artifact)

    np.testing.assert_array_equal(
        result["prediction"].to_numpy(),
        [0, 1],
    )


def test_missing_features():
    dataframe = pd.DataFrame({"Rate": [10, 100]})

    artifact = {
        "model": TestClassifier(),
        "feature_columns": ["Rate", "TCP"],
    }

    with pytest.raises(ValueError, match="Missing required features"):
        predict_traffic(dataframe, artifact)


def test_non_numeric_features():
    dataframe = pd.DataFrame(
        {
            "Rate": ["invalid", "100"],
            "TCP": [1, 0],
        }
    )

    artifact = {
        "model": TestClassifier(),
        "feature_columns": ["Rate", "TCP"],
    }

    with pytest.raises(ValueError, match="must be numeric"):
        predict_traffic(dataframe, artifact)
