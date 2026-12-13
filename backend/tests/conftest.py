"""Pytest path setup: make ``app`` importable when tests run from the repo
root (``python -m pytest backend/tests``), same trick as ml/tests/conftest."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
