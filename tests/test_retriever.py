from rag_engine.retriever import build_context, search


def test_threshold_splits_relevant_from_rejected(fake_collection):
    col = fake_collection({"hb.docx#1": 0.3, "hb.docx#2": 0.9})
    relevant, rejected = search(col, "q", top_k=5, max_distance=0.6)
    assert [h.id for h in relevant] == ["hb.docx#1"]
    assert [h.id for h in rejected] == ["hb.docx#2"]


def test_context_expands_within_section_and_dedupes(fake_collection):
    col = fake_collection({"hb.docx#1": 0.3, "hb.docx#0": 0.4})
    relevant, _ = search(col, "q", top_k=5, max_distance=0.6)
    context, passages = build_context(col, relevant)
    assert context.startswith("[1] hb.docx > Leave\n")
    assert context.count("25 days per year.") == 1      # shared neighbour sent once
    assert "Book trains." not in context                 # other section stays out
    assert len(passages["hb.docx#1"]) == 2               # hit + its same-section neighbour
