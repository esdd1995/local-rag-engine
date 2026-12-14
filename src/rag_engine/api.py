"""HTTP API (FastAPI) in front of the pipeline.

    GET  /api/health  -> {"chunks": 123, "embedding_model": "..."}
    GET  /api/models  -> ["llama3.2", ...]
    POST /api/ask     {"question": "...", "model": "", "max_distance": 0.6, "top_k": 5}
                      -> {"answer", "model", "sources": [...], "skipped": [...]}

Run:  python -m uvicorn rag_engine.api:app --port 8000
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .embeddings import EMBEDDING_MODEL_NAME
from .llm import LLMError, OllamaClient
from .pipeline import answer_question
from .vector_store import open_collection

app = FastAPI(title="local-rag-engine", version="0.1.0")


@lru_cache
def settings() -> Settings:
    return get_settings()


@lru_cache
def collection():
    """Opened once per process, not per request."""
    return open_collection(settings())


@lru_cache
def llm() -> OllamaClient:
    return OllamaClient(settings().ollama_url)


class AskRequest(BaseModel):
    question: str
    model: str = ""                                  # "" = server default
    max_distance: float | None = Field(None, ge=0, le=2)
    top_k: int | None = Field(None, ge=1, le=20)


@app.get("/api/health")
def health(col=Depends(collection)) -> dict:
    return {"chunks": col.count(), "embedding_model": EMBEDDING_MODEL_NAME}


@app.get("/api/models")
def models(client: OllamaClient = Depends(llm)) -> list[str]:
    try:
        return client.list_models()
    except LLMError as error:
        raise HTTPException(503, str(error)) from error


@app.post("/api/ask")
def ask(body: AskRequest, col=Depends(collection), client: OllamaClient = Depends(llm),
        cfg: Settings = Depends(settings)) -> dict:
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Please type a question.")
    if col.count() == 0:
        raise HTTPException(503, "The index is empty. Run: rag-engine ingest")
    try:
        model = client.resolve_model(body.model or cfg.model)
        answer = answer_question(
            col, question, model, client.chat,
            top_k=body.top_k or cfg.top_k,
            max_distance=body.max_distance if body.max_distance is not None else cfg.max_distance,
        )
    except LLMError as error:
        raise HTTPException(503, str(error)) from error
    return answer.to_dict()
