"""CLI script: bulk-ingest all PDFs in data/pdfs/ into ChromaDB.

Usage:
    python -m scripts.ingest            # interactive confirmation per PDF
    python -m scripts.ingest --yes      # auto-confirm all detected metadata
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config.settings as settings_mod
from ingestion.metadata_extractor import extract_metadata, normalize_company_name
from ingestion.pipeline import IngestionPipeline
from retrieval.vector_store import Embedder, VectorStore


def _confirm_metadata(auto: bool, meta_obj) -> dict | None:
    """Return confirmed metadata dict, or None to skip this PDF."""
    detected = {
        "company": meta_obj.company or "",
        "year": meta_obj.year or 0,
        "report_type": meta_obj.report_type or "annual_report",
        "source_file": meta_obj.source_file,
    }

    if auto:
        return detected

    print(f"\n  Detected company  : {detected['company']!r}  (conf={meta_obj.confidence.get('company', 0):.2f})")
    print(f"  Detected year     : {detected['year']}  (conf={meta_obj.confidence.get('year', 0):.2f})")
    print(f"  Detected type     : {detected['report_type']}")
    print("  Press Enter to accept, or type a new value (blank = keep).")

    company = input(f"  Company [{detected['company']}]: ").strip()
    if company:
        detected["company"] = normalize_company_name(company)

    year_raw = input(f"  Year [{detected['year']}]: ").strip()
    if year_raw:
        try:
            detected["year"] = int(year_raw)
        except ValueError:
            print("  Invalid year — keeping detected value.")

    report_type = input(f"  Report type [{detected['report_type']}]: ").strip()
    if report_type:
        detected["report_type"] = report_type

    skip = input("  Ingest this file? [Y/n]: ").strip().lower()
    if skip == "n":
        return None

    return detected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest annual report PDFs into ChromaDB.")
    parser.add_argument("--yes", action="store_true", help="Auto-confirm all detected metadata.")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="Directory of PDFs (default: data/pdfs/)")
    args = parser.parse_args(argv)

    pdf_dir: Path = args.pdf_dir or settings_mod.PDF_DIR
    chroma_path: str = str(settings_mod.CHROMA_PATH)

    if not pdf_dir.exists():
        print(f"PDF directory not found: {pdf_dir}")
        return 1

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {pdf_dir}")
        return 0

    store = VectorStore(path=chroma_path)
    embedder = Embedder()
    pipeline = IngestionPipeline(store=store, embedder=embedder)

    total_chunks = 0
    for pdf_path in pdfs:
        print(f"\n[{pdf_path.name}]")
        try:
            meta_obj = extract_metadata(str(pdf_path))
        except Exception as exc:
            print(f"  Metadata extraction failed: {exc} — skipping.")
            continue

        confirmed = _confirm_metadata(auto=args.yes, meta_obj=meta_obj)
        if confirmed is None:
            print("  Skipped.")
            continue

        try:
            count = pipeline.run(str(pdf_path), confirmed)
            print(f"  Ingested {count} chunks.")
            total_chunks += count
        except Exception as exc:
            print(f"  Ingestion failed: {exc}")
            continue

    print(f"\nDone. Total chunks in store: {store.count()} (added this run: {total_chunks})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
