from rag_engine.pipeline import answer_question


def test_llm_is_not_called_when_nothing_is_close(fake_collection):
    called = []
    answer = answer_question(fake_collection({"hb.docx#2": 0.95}), "capital of France?", "m",
                             chat=lambda *a, **k: called.append(a), top_k=5, max_distance=0.6)
    assert answer.text is None and called == []
    assert answer.to_dict()["skipped"][0]["source"] == "hb.docx"


def test_llm_gets_grounded_prompt_and_answer_is_serialised(fake_collection):
    seen = {}

    def fake_chat(model, system, user, on_token=None):
        seen.update(model=model, system=system, user=user)
        return "25 days [1]"

    answer = answer_question(fake_collection({"hb.docx#0": 0.2}), "How many leave days?", "m",
                             chat=fake_chat, top_k=5, max_distance=0.6)
    assert answer.text == "25 days [1]"
    assert "ONLY" in seen["system"]
    assert "25 days per year." in seen["user"] and "How many leave days?" in seen["user"]

    payload = answer.to_dict()
    source = payload["sources"][0]
    assert source["number"] == 1 and source["section"] == "Leave"
    assert source["text"] == "25 days per year.\nAsk 2 weeks ahead."   # breadcrumbs stripped
