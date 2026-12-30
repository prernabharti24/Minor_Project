"""Shared pytest configuration for the AASHRAY backend test-suite.

The floor-plan OCR pass (RapidOCR, optional dependency) takes several seconds
per image on CPU.  Tests disable it by default so the suite stays fast and
deterministic; OCR-specific tests enable it explicitly (or inject fake tokens).
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_floorplan_ocr_by_default(monkeypatch):
    monkeypatch.setenv("AASHRAY_FLOORPLAN_OCR", "0")
    yield
