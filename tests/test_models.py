import pandas as pd

from src.models.train import train_logistic_regression, train_random_forest


def test_logistic_regression_training():
    dataframe = pd.DataFrame(
        {
            "Rate": [10, 12, 15, 18, 100, 120, 150, 180],
            "TCP": [1, 1, 1, 1, 0, 0, 0, 0],
            "attack_type": [
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "DDoS-SYN_Flood",
                "DoS-TCP_Flood",
                "DoS-TCP_Flood",
            ],
            "binary_label": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )

    model, feature_columns = train_logistic_regression(dataframe)

    assert feature_columns == ["Rate", "TCP"]

    predictions = model.predict(dataframe[feature_columns])

    assert len(predictions) == len(dataframe)
    assert set(predictions).issubset({0, 1})


def test_logistic_regression_does_not_use_labels():
    dataframe = pd.DataFrame(
        {
            "Rate": [10, 20, 100, 200],
            "TCP": [1, 1, 0, 0],
            "attack_type": [
                "BenignTraffic",
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "DDoS-SYN_Flood",
            ],
            "binary_label": [0, 0, 1, 1],
        }
    )

    _, feature_columns = train_logistic_regression(dataframe)

    assert "attack_type" not in feature_columns
    assert "binary_label" not in feature_columns


def test_random_forest_training():
    dataframe = pd.DataFrame(
        {
            "Rate": [10, 12, 15, 18, 100, 120, 150, 180],
            "TCP": [1, 1, 1, 1, 0, 0, 0, 0],
            "attack_type": [
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "DDoS-SYN_Flood",
                "DoS-TCP_Flood",
                "DoS-TCP_Flood",
            ],
            "binary_label": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )

    model, feature_columns = train_random_forest(dataframe)

    predictions = model.predict(dataframe[feature_columns])

    assert feature_columns == ["Rate", "TCP"]
    assert len(predictions) == len(dataframe)
    assert set(predictions).issubset({0, 1})


def test_random_forest_does_not_use_labels():
    dataframe = pd.DataFrame(
        {
            "Rate": [10, 20, 100, 200],
            "TCP": [1, 1, 0, 0],
            "attack_type": [
                "BenignTraffic",
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "DoS-TCP_Flood",
            ],
            "binary_label": [0, 0, 1, 1],
        }
    )

    _, feature_columns = train_random_forest(dataframe)

    assert "attack_type" not in feature_columns
    assert "binary_label" not in feature_columns
