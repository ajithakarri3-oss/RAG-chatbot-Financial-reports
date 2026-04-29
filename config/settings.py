"""Central configuration. All tunable constants live here."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
PDF_DIR: Path = DATA_DIR / "pdfs"
CHROMA_PATH: Path = DATA_DIR / "chroma_db"

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_TIMEOUT_SECONDS: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

# OpenRouter
OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DEFAULT_MODEL: str = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-pro")

EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
CHROMA_COLLECTION: str = "annual_reports"

CHUNK_SIZE_TOKENS: int = 500
CHUNK_OVERLAP_TOKENS: int = 50
MIN_CHUNK_TOKENS: int = 100

TOP_K: int = 5
NEIGHBOR_WINDOW: int = 1

MAX_HISTORY_TURNS: int = 5

HEADER_FOOTER_FREQ_THRESHOLD: float = 0.8
SCANNED_PAGE_MIN_CHARS: int = 50
TOC_PAGE_MIN_LINES: int = 5
TOC_SCAN_PAGES: tuple[int, int] = (1, 8)
METADATA_SCAN_PAGES: int = 3

JUDGE_ENABLED_DEFAULT: bool = True
