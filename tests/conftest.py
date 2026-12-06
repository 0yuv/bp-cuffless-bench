"""Skip data-dependent tests when the raw dataset is absent.

The PPG-BP dataset is not vendored (it is several MB and licensed separately). A fresh
clone has no `data/` directory, so the data tests would fail even though the code is
correct. Skip them with a clear reason instead, so a clone shows green tests or a clean
skip, never a red failure caused by missing data.
"""

import pathlib

import pytest

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "Data File"


def pytest_collection_modifyitems(config, items):
    if DATA.exists():
        return
    skip = pytest.mark.skip(reason="raw PPG-BP dataset not present; see README download step")
    for item in items:
        item.add_marker(skip)
