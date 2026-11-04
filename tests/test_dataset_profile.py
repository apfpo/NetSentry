import pandas as pd

from src.data.dataset_profile import profile_dataset


def test_dataset_profile():
    dataframe = pd.DataFrame(
        {
            "Rate": [100, 200, 100],
            "TCP": [1, 1, 1],
            "attack_type": [
                "BenignTraffic",
                "DDoS-SYN_Flood",
                "BenignTraffic",
            ],
            "binary_label": [0, 1, 0],
        }
    )

    profile = profile_dataset(dataframe)

    assert profile.records == 3
    assert profile.features == 2
    assert profile.missing_values == 0
    assert profile.duplicate_rows == 1
    assert profile.conflicting_labels == 0
    assert profile.class_distribution["BenignTraffic"] == 2


def test_conflicting_labels():
    dataframe = pd.DataFrame(
        {
            "Rate": [100, 100],
            "TCP": [1, 1],
            "binary_label": [0, 1],
        }
    )

    profile = profile_dataset(dataframe)

    assert profile.conflicting_labels == 1
