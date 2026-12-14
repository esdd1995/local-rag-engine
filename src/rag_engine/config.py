"""All tunable settings in one place.

Values come from environment variables (or a `.env` file in the working
directory), so the CLI, the API and the tests share one source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Tiny .env reader: KEY=value lines, # comments. Real env vars win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(_env("RAG_DOCS_DIR", "data")))
    db_path: Path = field(default_factory=lambda: Path(_env("RAG_DB_PATH", "chroma_db")))
    collection: str = field(default_factory=lambda: _env("RAG_COLLECTION", "documents"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    # Empty string = first model Ollama reports as installed.
    model: str = field(default_factory=lambda: _env("RAG_MODEL", ""))
    # How many nearest chunks to pull from the vector store (before filtering).
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))
    # Cosine distance cutoff: 0 = same meaning, 1 = unrelated. Hits above this
    # are dropped so the LLM never sees text that is merely "the least bad match".
    # 0.6 suits all-MiniLM-L6-v2; tune it on your own documents.
    max_distance: float = field(default_factory=lambda: float(_env("RAG_MAX_DISTANCE", "0.6")))
    # Upper bound for one chunk's body, in characters.
    chunk_size: int = field(default_factory=lambda: int(_env("RAG_CHUNK_SIZE", "800")))


def get_settings() -> Settings:
    _load_dotenv()
    return Settings()
