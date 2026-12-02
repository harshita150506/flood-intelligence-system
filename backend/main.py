"""Backwards-compatible ASGI entrypoint.

Supports running from either:
- ``backend/``: ``uvicorn main:app --reload`` or ``uvicorn app.main:app --reload``
- project root: ``uvicorn backend.main:app --reload``
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, create_app  # noqa: E402, F401
