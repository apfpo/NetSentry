import pandas as pd
import pytest

from src.data.split_dataset import split_dataset


@pytest.fixture
def sample_dataset():
    rows = []
    classes = [
        "BenignTraffic",
        "DDoS-SYN_Flood",
        "DoS-TCP_Flood",
        "Mirai-greeth_flood",
        "Recon-PortScan",
    ]

    for class_index, attack_type in enumerate(classes):
        for index in range(40):
            rows.append(
                {
                    "Rate": class_index * 1000 + index,
                    "TCP": index % 2,
                    "attack_type": attack_type,
                    "binary_label": int(class_index != 0),
                }
            )

    rows.append(rows[0].copy())

    return pd.DataFrame(rows)


def test_split_sizes(sample_dataset):
    splits = split_dataset(sample_dataset)

    assert len(splits["train"]) == 112
    assert len(splits["validation"]) == 24
    assert len(splits["test"]) == 24
    assert len(splits["unseen_test"]) == 40


def test_unseen_attack_is_excluded(sample_dataset):
    splits = split_dataset(sample_dataset)

    for name in ["train", "validation", "test"]:
        assert "Recon-PortScan" not in set(splits[name]["attack_type"])

    assert set(splits["unseen_test"]["attack_type"]) == {"Recon-PortScan"}


def test_no_duplicate_features_between_splits(sample_dataset):
    splits = split_dataset(sample_dataset)

    combined = pd.concat(splits.values(), ignore_index=True)

    assert not combined.duplicated(subset=["Rate", "TCP"]).any()


def test_reproducible_split(sample_dataset):
    first = split_dataset(sample_dataset)
    second = split_dataset(sample_dataset)

    for name in first:
        pd.testing.assert_frame_equal(
            first[name],
            second[name],
        )
