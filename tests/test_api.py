import pytest
from fastapi.testclient import TestClient

from rag_engine import api
from rag_engine.config import Settings
from rag_engine.llm import LLMError


class FakeLLM:
    def __init__(self, models=("llama3.2",), fail=False):
        self.models, self.fail = list(models), fail

    def list_models(self):
        if self.fail:
            raise LLMError("Can't reach Ollama")
        return self.models

    def resolve_model(self, wanted=""):
        self.list_models()
        return wanted or self.models[0]

    def chat(self, model, system, user, on_token=None):
        return "25 days [1]"


@pytest.fixture
def client(fake_collection):
    def make(distances, llm=None):
        api.app.dependency_overrides = {
            api.collection: lambda: fake_collection(distances),
            api.llm: lambda: llm or FakeLLM(),
            api.settings: lambda: Settings(),
        }
        return TestClient(api.app)
    yield make
    api.app.dependency_overrides = {}


def test_ask_returns_answer_with_sources(client):
    response = client({"hb.docx#0": 0.2, "hb.docx#2": 0.9}).post("/api/ask", json={"question": "leave?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "25 days [1]" and data["model"] == "llama3.2"
    assert [s["number"] for s in data["sources"]] == [1]
    assert data["skipped"][0]["section"] == "Travel"


def test_ask_rejects_empty_question(client):
    assert client({}).post("/api/ask", json={"question": "  "}).status_code == 400


def test_ollama_down_is_a_503(client):
    response = client({"hb.docx#0": 0.2}, FakeLLM(fail=True)).post("/api/ask", json={"question": "q"})
    assert response.status_code == 503 and "Ollama" in response.json()["detail"]
