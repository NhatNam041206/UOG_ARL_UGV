"""Pytest hooks for the repository (kept here, not in pyproject.toml).

`real_data` marks tests that read the real dataset archives. They are deselected unless the
environment variable LEAFBOT_REAL_DATA_ZIPS points at a folder that holds the zips, so the default
run stays synthetic and fast.
"""

from __future__ import annotations

import os

import pytest

REAL_DATA_ENV = "LEAFBOT_REAL_DATA_ZIPS"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"real_data: reads the real archives in ${REAL_DATA_ENV}; deselected unless it is set",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get(REAL_DATA_ENV):
        return
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        (deselected if item.get_closest_marker("real_data") else kept).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
