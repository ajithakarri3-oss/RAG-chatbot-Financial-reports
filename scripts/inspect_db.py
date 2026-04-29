"""Inspect what's actually stored in Chroma.

Usage:
    python -m scripts.inspect_db                    # summary only
    python -m scripts.inspect_db --limit 10         # show first 10 chunks
    python -m scripts.inspect_db --section financial_statements
    python -m scripts.inspect_db --company "indus towers"
    python -m scripts.inspect_db --page 166
    python -m scripts.inspect_db --by-section       # chunk count per section
    python -m scripts.inspect_db --full             # dump full chunk text (not truncated)
"""
from __future__ import annotations

import argparse
from collections import Counter

import chromadb

from config.settings import CHROMA_PATH

_COLLECTION = "annual_reports"


def _open_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(_COLLECTION)


def _print_chunk(cid: str, doc: str, meta: dict, full: bool = False) -> None:
    print("─" * 70)
    print(f"id        : {cid}")
    print(f"company   : {meta.get('company')}")
    print(f"year      : {meta.get('year')}")
    print(f"section   : {meta.get('section')}")
    print(f"page      : {meta.get('page')}")
    print(f"chunk_idx : {meta.get('chunk_index')}")
    print(f"chunk_type: {meta.get('chunk_type')}")
    print(f"source    : {meta.get('source_file')}")
    if full:
        print(f"text      : {doc}")
    else:
        snippet = doc[:400]
        suffix = "..." if len(doc) > 400 else ""
        print(f"text      : {snippet}{suffix}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Chroma vector store contents.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Print first N chunks (default: 0 = none)")
    ap.add_argument("--section", help="Filter by section tag")
    ap.add_argument("--company", help="Filter by company tag")
    ap.add_argument("--year", type=int, help="Filter by year tag")
    ap.add_argument("--page", type=int, help="Filter by page number")
    ap.add_argument("--by-section", action="store_true",
                    help="Show chunk counts per section")
    ap.add_argument("--by-company", action="store_true",
                    help="Show chunk counts per (company, year)")
    ap.add_argument("--full", action="store_true",
                    help="Print full chunk text (not truncated)")
    args = ap.parse_args()

    col = _open_collection()
    total = col.count()
    print(f"Collection: {_COLLECTION}")
    print(f"Total chunks: {total}")
    if total == 0:
        return 0

    # Build optional metadata filter
    conditions = []
    if args.section:
        conditions.append({"section": {"$eq": args.section}})
    if args.company:
        conditions.append({"company": {"$eq": args.company}})
    if args.year is not None:
        conditions.append({"year": {"$eq": args.year}})
    if args.page is not None:
        conditions.append({"page": {"$eq": args.page}})

    where = None
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    # Aggregations
    if args.by_section or args.by_company:
        raw = col.get(where=where, include=["metadatas"])
        if args.by_section:
            counts = Counter(m.get("section", "?") for m in raw["metadatas"])
            print("\nChunks per section:")
            for section, n in counts.most_common():
                print(f"  {section:<25} {n}")
        if args.by_company:
            counts = Counter(
                (m.get("company", "?"), m.get("year", "?"))
                for m in raw["metadatas"]
            )
            print("\nChunks per (company, year):")
            for (c, y), n in counts.most_common():
                print(f"  {c} {y:<6} {n}")

    # Per-chunk listing
    if args.limit > 0:
        raw = col.get(
            where=where,
            include=["documents", "metadatas"],
            limit=args.limit,
        )
        print(f"\nShowing {len(raw['ids'])} chunk(s)"
              f"{' (filtered)' if where else ''}:")
        for cid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
            _print_chunk(cid, doc, meta, full=args.full)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
