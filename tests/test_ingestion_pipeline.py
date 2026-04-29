"""Epic 7 tests: ingestion orchestration (Stories 7.1–7.2)."""
from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Story 7.1 — Pipeline runs against confirmed metadata
# ---------------------------------------------------------------------------

def test_pipeline_e2e(clean_report_pdf: Path, tmp_path: Path) -> None:
    """Full parse → section detect → chunk → embed → store round-trip."""
    from ingestion.pipeline import IngestionPipeline
    from retrieval.vector_store import VectorStore

    store = VectorStore(path=str(tmp_path / "chroma"))
    pipeline = IngestionPipeline(store=store)

    confirmed = {
        "company": "acme",
        "year": 2024,
        "report_type": "annual_report",
        "source_file": str(clean_report_pdf),
    }

    count = pipeline.run(str(clean_report_pdf), confirmed)

    assert count > 0, "Pipeline should add at least one chunk"
    assert store.count() == count, "Store count should match returned count"


def test_pipeline_chunks_carry_confirmed_metadata(clean_report_pdf: Path, tmp_path: Path) -> None:
    from ingestion.pipeline import IngestionPipeline
    from retrieval.vector_store import VectorStore

    store = VectorStore(path=str(tmp_path / "chroma"))
    pipeline = IngestionPipeline(store=store)

    confirmed = {
        "company": "zephyr",
        "year": 2023,
        "report_type": "annual_report",
        "source_file": str(clean_report_pdf),
    }

    pipeline.run(str(clean_report_pdf), confirmed)

    results = store.get(where={"company": "zephyr"})
    assert len(results) > 0, "Should find chunks filtered by confirmed company"
    for r in results:
        assert r["metadata"]["company"] == "zephyr"
        assert r["metadata"]["year"] == 2023


def test_pipeline_chunk_indexes_sequential(clean_report_pdf: Path, tmp_path: Path) -> None:
    from ingestion.pipeline import IngestionPipeline
    from retrieval.vector_store import VectorStore

    store = VectorStore(path=str(tmp_path / "chroma"))
    pipeline = IngestionPipeline(store=store)

    confirmed = {
        "company": "acme",
        "year": 2024,
        "report_type": "annual_report",
        "source_file": str(clean_report_pdf),
    }
    count = pipeline.run(str(clean_report_pdf), confirmed)

    all_chunks = store.get(where={"company": "acme"})
    indexes = sorted(r["metadata"]["chunk_index"] for r in all_chunks)
    assert indexes == list(range(count)), f"Expected sequential indexes 0..{count-1}"


# ---------------------------------------------------------------------------
# Story 7.2 — CLI ingest script with --yes flag
# ---------------------------------------------------------------------------

def test_cli_ingest_yes_flag(clean_report_pdf: Path, tmp_path: Path, monkeypatch) -> None:
    """Running scripts.ingest.main with --yes should ingest PDFs into the store."""
    import scripts.ingest as ingest_mod

    # Point the CLI at a temp pdf dir and temp chroma dir
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    chroma_dir = tmp_path / "chroma"

    # Copy fixture PDF into the temp pdf dir
    import shutil
    dest = pdf_dir / "acme_annual_report_2024.pdf"
    shutil.copy(str(clean_report_pdf), str(dest))

    # Patch settings so the CLI uses our tmp dirs
    import config.settings as settings_mod
    monkeypatch.setattr(settings_mod, "PDF_DIR", pdf_dir)
    monkeypatch.setattr(settings_mod, "CHROMA_PATH", chroma_dir)

    exit_code = ingest_mod.main(["--yes"])

    assert exit_code == 0

    from retrieval.vector_store import VectorStore
    store = VectorStore(path=str(chroma_dir))
    assert store.count() > 0, "CLI ingest should have added chunks to the store"
