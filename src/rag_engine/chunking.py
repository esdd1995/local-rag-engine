"""Structure-aware chunking.

Instead of fixed-size windows with overlap, chunks follow the document's own
structure: Word heading sections and paragraphs, PDF sentences, Excel rows.

Two properties matter:

* Self-contained. A chunk never crosses a section/page/sheet boundary, never
  cuts a sentence, and starts with a breadcrumb such as
  `[handbook.docx > Leave > Sick leave]` (Excel chunks also repeat the header
  row). Read alone, by a human or by the embedding model, it still says
  what it is about.
* Linked. Every chunk stores `prev_id` / `next_id`, `chunk_index`,
  `total_chunks` and `section`, so retrieval can expand a hit with its
  neighbours or pull a whole section back in reading order.
"""

from __future__ import annotations

import re

from .document_loaders import Document

DEFAULT_CHUNK_SIZE = 800

Unit = tuple[str, str]          # (section, text)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _docx_units(doc: Document) -> list[Unit]:
    headings: list[str] = []
    units: list[Unit] = []
    for line in doc.text.split("\n"):
        match = re.match(r"^(#+) (.*)", line)
        if match:
            level = len(match.group(1))
            headings = headings[: level - 1] + [match.group(2)]
        else:
            units.append((" > ".join(headings), line))
    return units


def _pdf_units(doc: Document) -> list[Unit]:
    # PDF line breaks are layout, not meaning: flatten, then split by sentence.
    text = " ".join(doc.text.split())
    return [(f"page {doc.metadata['page']}", s) for s in split_sentences(text)]


def _xlsx_units(doc: Document) -> list[Unit]:
    # The header row is attached to every chunk separately, see chunk_documents().
    return [(f"sheet {doc.metadata['sheet']}", row) for row in doc.text.split("\n")[1:]]


_UNIT_SPLITTERS = {"docx": _docx_units, "pdf": _pdf_units, "xlsx": _xlsx_units}


def _split_long(text: str, max_chars: int) -> list[str]:
    """Too long: cut by sentence; a sentence still too long: cut by word."""
    if len(text) <= max_chars:
        return [text]
    pieces = []
    for sentence in split_sentences(text):
        current = ""
        for word in sentence.split():
            if current and len(current) + 1 + len(word) > max_chars:
                pieces.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        pieces.append(current)
    return pieces


def _pack(units: list[Unit], max_chars: int) -> list[Unit]:
    """Greedily merge neighbouring units of the same section up to max_chars."""
    chunks: list[Unit] = []
    for section, text in units:
        for piece in _split_long(text, max_chars):
            if chunks and chunks[-1][0] == section and len(chunks[-1][1]) + 1 + len(piece) <= max_chars:
                chunks[-1] = (section, chunks[-1][1] + "\n" + piece)
            else:
                chunks.append((section, piece))
    return chunks


def chunk_id(source: str, index: int) -> str:
    """Deterministic id, so re-ingesting a file overwrites instead of duplicating."""
    return f"{source}#{index}"


def chunk_documents(documents: list[Document], max_chars: int = DEFAULT_CHUNK_SIZE) -> list[Document]:
    by_file: dict[str, list[Document]] = {}
    for doc in documents:
        by_file.setdefault(doc.metadata["source"], []).append(doc)

    chunks: list[Document] = []
    for source, docs in by_file.items():
        pieces = [
            (doc, section, body)
            for doc in docs
            for section, body in _pack(_UNIT_SPLITTERS[doc.metadata["file_type"]](doc), max_chars)
        ]
        total = len(pieces)
        for i, (doc, section, body) in enumerate(pieces):
            breadcrumb = f"[{source} > {section}]" if section else f"[{source}]"
            if doc.metadata["file_type"] == "xlsx":
                breadcrumb += "\nColumns: " + doc.text.split("\n")[0]
            chunks.append(Document(f"{breadcrumb}\n{body}", {
                **doc.metadata,
                "section": section,
                "chunk_index": i,
                "total_chunks": total,
                "prev_id": chunk_id(source, i - 1) if i > 0 else "",
                "next_id": chunk_id(source, i + 1) if i < total - 1 else "",
            }))
    return chunks


def strip_breadcrumb(text: str) -> str:
    """Drop the leading `[file > section]` line (for display, where it is redundant)."""
    first, _, rest = text.partition("\n")
    return rest if first.startswith("[") and rest else text
