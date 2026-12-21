"""Pytest configuration: market_data marker, skipped when the API keys are absent."""

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs live market data (DATALOADER_API_KEY, MASSIVE_API_KEY)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)
