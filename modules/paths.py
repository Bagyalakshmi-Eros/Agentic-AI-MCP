from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """
    Canonical project root resolver.

    This repo is standardized to run from the project root (where README.md lives).
    """
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = project_root()

DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MEMORY_DIR = DATA_DIR / "memory"

