"""Repo-root pytest configuration: make `phase2` and `referencias` importable."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "referencias"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
