from rag_engine.chunking import chunk_documents, strip_breadcrumb
from rag_engine.document_loaders import Document


def test_docx_sections_are_kept_apart():
    doc = Document("# Leave\n25 days per year.\n## Sick\nBring a note.\n# Travel\nBook trains.",
                   {"source": "hb.docx", "file_type": "docx"})
    chunks = chunk_documents([doc])
    assert [c.metadata["section"] for c in chunks] == ["Leave", "Leave > Sick", "Travel"]
    assert chunks[1].text == "[hb.docx > Leave > Sick]\nBring a note."


def test_chunks_are_linked_in_reading_order():
    doc = Document("# A\none\n# B\ntwo\n# C\nthree", {"source": "f.docx", "file_type": "docx"})
    m = [c.metadata for c in chunk_documents([doc])]
    assert (m[0]["prev_id"], m[0]["next_id"]) == ("", "f.docx#1")
    assert (m[2]["prev_id"], m[2]["next_id"]) == ("f.docx#1", "")
    assert all(x["total_chunks"] == 3 for x in m)


def test_long_paragraph_is_cut_at_sentence_boundaries():
    text = " ".join(f"Sentence number {i} is here." for i in range(50))
    chunks = chunk_documents([Document(text, {"source": "long.docx", "file_type": "docx"})], max_chars=200)
    assert len(chunks) > 1
    for c in chunks:
        body = c.text.split("\n", 1)[1]
        assert len(body) <= 200 and body.endswith(".")


def test_pdf_chunk_links_cross_pages():
    pages = [Document("First page. It has two sentences.", {"source": "r.pdf", "file_type": "pdf", "page": 1}),
             Document("Second page.", {"source": "r.pdf", "file_type": "pdf", "page": 2})]
    chunks = chunk_documents(pages)
    assert [c.metadata["section"] for c in chunks] == ["page 1", "page 2"]
    assert chunks[0].metadata["next_id"] == "r.pdf#1"


def test_xlsx_header_is_repeated_in_every_chunk():
    sheet = Document("Product | Price\nLaptop | 1200\nMouse | 20",
                     {"source": "p.xlsx", "file_type": "xlsx", "sheet": "Prices"})
    chunks = chunk_documents([sheet], max_chars=15)
    assert len(chunks) == 2
    for c in chunks:
        assert c.text.startswith("[p.xlsx > sheet Prices]\nColumns: Product | Price\n")


def test_strip_breadcrumb():
    assert strip_breadcrumb("[a.docx > X]\nbody") == "body"
    assert strip_breadcrumb("no breadcrumb") == "no breadcrumb"
