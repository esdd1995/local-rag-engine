"""Ingestion: turn .docx, .xlsx and .pdf files into plain-text `Document`s.

Granularity follows the format, so every piece can be cited precisely:
    .pdf  -> one Document per page
    .xlsx -> one Document per sheet
    .docx -> one Document per file; headings are kept as Markdown (#, ##, ...)
             and tables are flattened row by row, in reading order
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document as DocxFile
from docx.table import Table
from openpyxl import load_workbook
from pypdf import PdfReader

log = logging.getLogger(__name__)


@dataclass
class Document:
    """A piece of text plus where it came from (source, page, sheet, ...)."""

    text: str
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return f"Document(metadata={self.metadata}, text='{preview}...')"


def load_docx(path: Path) -> list[Document]:
    doc = DocxFile(str(path))
    lines: list[str] = []
    for block in doc.iter_inner_content():          # paragraphs AND tables, in order
        if isinstance(block, Table):
            lines.extend(" | ".join(c.text.strip() for c in row.cells) for row in block.rows)
            continue
        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""
        if style == "Title":
            lines.append(f"# {text}")
        elif style.startswith("Heading ") and style[8:].isdigit():
            lines.append("#" * int(style[8:]) + " " + text)
        else:
            lines.append(text)
    return [Document("\n".join(lines), {"source": path.name, "file_type": "docx"})]


def load_xlsx(path: Path) -> list[Document]:
    # data_only=True returns the cached value of formulas, not "=A1+A2".
    workbook = load_workbook(str(path), data_only=True, read_only=True)
    documents = []
    try:
        for sheet in workbook.worksheets:
            lines = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if v is None else str(v) for v in row]
                if any(cells):
                    lines.append(" | ".join(cells))
            if lines:
                documents.append(Document("\n".join(lines), {
                    "source": path.name, "file_type": "xlsx", "sheet": sheet.title,
                }))
    finally:
        workbook.close()
    return documents


def load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    total = len(reader.pages)
    documents = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        # Scanned pages have no text layer. OCR is out of scope, so skip them.
        if text:
            documents.append(Document(text, {
                "source": path.name, "file_type": "pdf", "page": number, "total_pages": total,
            }))
    return documents


LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".docx": load_docx,
    ".xlsx": load_xlsx,
    ".pdf": load_pdf,
}


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path.name})")
    return loader(path)


def load_directory(folder: str | Path) -> list[Document]:
    """Load every supported file in `folder`. A broken file is logged, not fatal."""
    documents: list[Document] = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in LOADERS or path.name.startswith("~$"):  # ~$ = Office lock file
            continue
        try:
            documents.extend(load_file(path))
        except Exception as error:  # noqa: BLE001 - one bad file must not stop the batch
            log.warning("Could not read %s: %s", path.name, error)
    return documents
