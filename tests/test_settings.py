"""Epic 1 tests: settings module + section taxonomy."""
from __future__ import annotations

from pathlib import Path


def test_settings_constants_exist() -> None:
    """Story 1.3: every constant the rest of the codebase depends on must exist with sane types."""
    from config import settings

    assert isinstance(settings.OLLAMA_MODEL, str) and settings.OLLAMA_MODEL
    assert isinstance(settings.EMBEDDING_MODEL, str) and settings.EMBEDDING_MODEL
    assert settings.EMBEDDING_DIM == 384
    assert settings.CHUNK_SIZE_TOKENS == 500
    assert settings.CHUNK_OVERLAP_TOKENS == 50
    assert settings.MIN_CHUNK_TOKENS == 100
    assert settings.TOP_K == 5
    assert settings.NEIGHBOR_WINDOW == 1
    assert settings.MAX_HISTORY_TURNS == 5
    assert isinstance(settings.CHROMA_PATH, Path)
    assert isinstance(settings.PDF_DIR, Path)


def test_taxonomy_shape() -> None:
    """Story 1.4: 8 sections, every section has a non-empty keyword list, no duplicates."""
    from config.section_taxonomy import SECTIONS, SECTION_KEYWORDS, REPORT_TYPES

    assert len(SECTIONS) == 8
    assert len(set(SECTIONS)) == 8, "section names must be unique"

    # Every section except 'unknown' has keywords.
    for section in SECTIONS:
        if section == "unknown":
            continue
        assert section in SECTION_KEYWORDS, f"{section} missing from SECTION_KEYWORDS"
        assert len(SECTION_KEYWORDS[section]) > 0

    # Report-type list has the four canonical values.
    assert set(REPORT_TYPES) == {
        "annual_report",
        "investor_presentation",
        "sustainability_report",
        "quarterly_report",
    }


def test_keyword_lists_are_lowercase() -> None:
    """All keywords are lowercased so the classifier can do a single .lower() compare."""
    from config.section_taxonomy import SECTION_KEYWORDS

    for section, kws in SECTION_KEYWORDS.items():
        for kw in kws:
            assert kw == kw.lower(), f"{section!r} keyword {kw!r} is not lowercase"
