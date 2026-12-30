"""Test fixtures that also work in managed Windows workspaces."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path():
    # pytest's default uses a private-mode directory. In some managed Windows
    # sandboxes that ACL prevents its own later cleanup; use a normal directory.
    path = Path(__file__).resolve().parents[1] / "outputs" / "_test_runs" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    yield path
    shutil.rmtree(path, ignore_errors=True)
