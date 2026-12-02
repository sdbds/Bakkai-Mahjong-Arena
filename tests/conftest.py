"""Ensure local `python/` sources are importable when running `pytest` from a fresh clone."""

from __future__ import annotations

import importlib.util
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

_PYTHON_SRC = Path(__file__).resolve().parent.parent / "python"
_PYTHON_SRC_STR = str(_PYTHON_SRC)
_LOCAL_PKG_DIR = _PYTHON_SRC / "bakkai_arena"


def _has_local_native_extension() -> bool:
    return any((_LOCAL_PKG_DIR / f"_native{suffix}").is_file() for suffix in EXTENSION_SUFFIXES)


if _PYTHON_SRC_STR not in sys.path:
    if _has_local_native_extension() or importlib.util.find_spec("bakkai_arena") is None:
        sys.path.insert(0, _PYTHON_SRC_STR)
    else:
        sys.path.append(_PYTHON_SRC_STR)
