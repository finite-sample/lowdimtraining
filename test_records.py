import csv
from pathlib import Path

import pytest

from summarize import summarize


@pytest.mark.parametrize(
    "name,rows",
    [("runs", 720), ("check", 150), ("refresh", 120), ("wider", 120)],
)
def test_benchmark_records(name, rows):
    path = Path(__file__).with_name(name + ".csv")
    with path.open() as src:
        data = list(csv.DictReader(src))
    assert len(data) == rows
    assert all(0 <= float(row["accuracy"]) <= 1 for row in data)
    assert all(float(row["loss"]) > 0 for row in data)
    assert all(float(row["seconds"]) > 0 for row in data)
    summarize(path)
