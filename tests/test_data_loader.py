import pandas as pd
import pytest

from src.data_loader import DataValidationError, load_csv


def test_load_valid_csv():
    content = b"flow_duration,packet_rate\n10,100\n20,200\n"

    result = load_csv(content)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (2, 2)
    assert list(result.columns) == [
        "flow_duration",
        "packet_rate",
    ]


def test_load_empty_csv():
    content = b"flow_duration,packet_rate\n"

    with pytest.raises(DataValidationError):
        load_csv(content)


def test_load_invalid_csv():
    content = b"\xff\xfe\xfa"

    with pytest.raises(DataValidationError):
        load_csv(content)
