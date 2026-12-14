from rag_engine.retriever import build_context, merge_hits, search


def test_threshold_splits_relevant_from_rejected(fake_collection):
    col = fake_collection({"hb.docx#1": 0.3, "hb.docx#2": 0.9})
    relevant, rejected = search(col, "q", top_k=5, max_distance=0.6)
    assert [h.id for h in relevant] == ["hb.docx#1"]
    assert [h.id for h in rejected] == ["hb.docx#2"]


def test_window_stays_inside_the_section(fake_collection):
    col = fake_collection({"hb.docx#1": 0.3})
    relevant, _ = search(col, "q", top_k=5, max_distance=0.6)
    [source] = merge_hits(col, relevant)
    assert [i for i, _ in source.chunks] == ["hb.docx#0", "hb.docx#1"]   # Travel#2 left out


def test_neighbouring_hits_become_one_source(fake_collection):
    # Two hits next to each other in the same section used to come back as
    # [1] and [2] with the same passage text. Now they are one source.
    col = fake_collection({"hb.docx#0": 0.4, "hb.docx#1": 0.3})
    relevant, _ = search(col, "q", top_k=5, max_distance=0.6)
    sources = merge_hits(col, relevant)
    assert len(sources) == 1
    assert sources[0].distance == 0.3                                  # best hit leads
    assert {h.id for h in sources[0].hits} == {"hb.docx#0", "hb.docx#1"}
    context = build_context(sources)
    assert context.startswith("[1] hb.docx > Leave\n")
    assert "[2]" not in context
    assert context.count("25 days per year.") == 1


def test_repeated_text_is_cited_once(fake_collection):
    col = fake_collection({"f.pdf#0": 0.2, "f.pdf#1": 0.25})
    relevant, _ = search(col, "q", top_k=5, max_distance=0.6)
    sources = merge_hits(col, relevant)
    assert [s.location for s in sources] == ["f.pdf > page 1"]


def test_distinct_sources_keep_their_own_numbers(fake_collection):
    col = fake_collection({"hb.docx#0": 0.3, "f.pdf#0": 0.4})
    relevant, _ = search(col, "q", top_k=5, max_distance=0.6)
    context = build_context(merge_hits(col, relevant))
    assert "[1] hb.docx > Leave" in context and "[2] f.pdf > page 1" in context
