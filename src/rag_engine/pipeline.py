"""The RAG pipeline: retrieve -> (maybe) generate. Shared by the CLI and the API."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .chunking import strip_breadcrumb
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retriever import Hit, build_context, search

# (model, system, user, on_token) -> answer. OllamaClient.chat fits; tests pass a fake.
ChatFn = Callable[..., str]


@dataclass
class Answer:
    text: str | None                    # None = nothing relevant, so the LLM was not called
    model: str
    sources: list[Hit] = field(default_factory=list)
    rejected: list[Hit] = field(default_factory=list)
    passages: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The JSON shape returned by POST /api/ask."""
        def describe(hit: Hit, number: int | None = None) -> dict:
            info = {"number": number, "source": hit.metadata["source"],
                    "section": hit.metadata["section"], "distance": round(hit.distance, 3)}
            if number is not None:
                info["text"] = "\n".join(strip_breadcrumb(t) for t in self.passages.get(hit.id, []))
            return info

        return {
            "answer": self.text,
            "model": self.model,
            "sources": [describe(h, n) for n, h in enumerate(self.sources, start=1)],
            "skipped": [describe(h) for h in self.rejected],
        }


def answer_question(collection, question: str, model: str, chat: ChatFn, *,
                    top_k: int, max_distance: float,
                    on_token: Callable[[str], None] | None = None) -> Answer:
    """Retrieve, and only if something relevant came back, generate a grounded answer."""
    relevant, rejected = search(collection, question, top_k, max_distance)
    if not relevant:
        return Answer(None, model, [], rejected)
    context, passages = build_context(collection, relevant)
    text = chat(model, SYSTEM_PROMPT, build_user_prompt(question, context), on_token=on_token)
    return Answer(text, model, relevant, rejected, passages)
