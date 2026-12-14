"""Each test writes its own tiny file into a temp folder: no fixtures on disk."""

from pathlib import Path

import pytest
from docx import Document as DocxFile
from openpyxl import Workbook

from rag_engine.document_loaders import load_directory, load_file


def make_docx(path: Path):
    doc = DocxFile()
    doc.add_paragraph("Employees get 25 days of paid leave per year.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Sick leave", "10"
    doc.save(path)


def make_xlsx(path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Products"
    ws.append(["Product", "Price"])
    ws.append(["Laptop", 1200])
    wb.create_sheet("Staff").append(["Sara", "Engineer"])
    wb.save(path)


def make_pdf(path: Path, pages: list[str]):
    """Hand-written minimal PDF (catalog, page tree, font, one content stream per page)."""
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 750 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


def test_docx_reads_paragraphs_and_tables(tmp_path):
    make_docx(tmp_path / "policy.docx")
    docs = load_file(tmp_path / "policy.docx")
    assert len(docs) == 1
    assert "25 days" in docs[0].text
    assert "Sick leave | 10" in docs[0].text
    assert docs[0].metadata["file_type"] == "docx"


def test_docx_headings_become_markdown(tmp_path):
    doc = DocxFile()
    doc.add_heading("Leave", level=1)
    doc.add_paragraph("Employees get 25 days.")
    doc.add_heading("Sick leave", level=2)
    doc.add_paragraph("Bring a note after 3 days.")
    doc.save(tmp_path / "handbook.docx")
    lines = load_file(tmp_path / "handbook.docx")[0].text.split("\n")
    assert lines == ["# Leave", "Employees get 25 days.", "## Sick leave", "Bring a note after 3 days."]


def test_xlsx_one_document_per_sheet(tmp_path):
    make_xlsx(tmp_path / "inventory.xlsx")
    docs = load_file(tmp_path / "inventory.xlsx")
    assert [d.metadata["sheet"] for d in docs] == ["Products", "Staff"]
    assert "Laptop | 1200" in docs[0].text


def test_pdf_one_document_per_page(tmp_path):
    make_pdf(tmp_path / "report.pdf", ["Revenue grew 12 percent.", "New office in Berlin."])
    docs = load_file(tmp_path / "report.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Berlin" in docs[1].text


def test_unsupported_type_raises():
    with pytest.raises(ValueError):
        load_file("notes.txt")


def test_directory_skips_unsupported_files(tmp_path):
    make_docx(tmp_path / "policy.docx")
    make_xlsx(tmp_path / "inventory.xlsx")
    make_pdf(tmp_path / "report.pdf", ["Page one.", "Page two."])
    (tmp_path / "notes.txt").write_text("ignored")
    assert len(load_directory(tmp_path)) == 5        # 1 docx + 2 sheets + 2 pages
