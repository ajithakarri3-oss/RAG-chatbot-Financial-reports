"""Epic 1 tests: project skeleton, package imports, third-party dependencies."""
from __future__ import annotations

import importlib

import pytest


def test_first_party_packages_importable() -> None:
    """Story 1.1: every package directory imports without error."""
    for pkg in ("config", "ingestion", "retrieval", "generation", "memory"):
        importlib.import_module(pkg)


def test_required_imports() -> None:
    """Story 1.2: every third-party dependency listed in requirements.txt is importable."""
    for mod in (
        "fitz",
        "pdfplumber",
        "chromadb",
        "sentence_transformers",
        "ollama",
        "streamlit",
        "pytest",
    ):
        importlib.import_module(mod)


@pytest.mark.parametrize(
    "subpath",
    [
        "config",
        "ingestion",
        "retrieval",
        "generation",
        "memory",
        "tests",
        "scripts",
        "data/pdfs",
        "data/chroma_db",
    ],
)
def test_directory_layout(subpath: str) -> None:
    """Story 1.1: PRD §4 directory tree exists."""
    from config.settings import PROJECT_ROOT

    assert (PROJECT_ROOT / subpath).is_dir(), f"{subpath} missing from project root"
