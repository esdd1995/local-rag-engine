"""Retrieval: similarity search with a distance threshold, then context expansion.

1. Dense retrieval: top-k nearest chunks by cosine distance.
2. Threshold: drop hits farther than `max_distance`. A vector store always
   returns k results, even for questions the corpus knows nothing about;
   without a cutoff the LLM would be handed noise.
3. Context expansion ("small-to-big"): each kept hit is widened with its
   previous and next chunk from the same section, following the links the
   chunker stored. Neighbours shared by two hits are sent once.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    id: str
    metadata: dict
    distance: float

    @property
    def location(self) -> str:
        """Human-readable location, e.g. 'report.pdf > page 3'."""
        section = self.metadata.get("section")
        return f"{self.metadata['source']} > {section}" if section else self.metadata["source"]


def search(collection, query: str, top_k: int, max_distance: float) -> tuple[list[Hit], list[Hit]]:
    """Return (relevant, rejected): hits within the threshold and those beyond it."""
    result = collection.query(query_texts=[query], n_results=top_k)
    hits = [
        Hit(id_, meta, dist)
        for id_, meta, dist in zip(result["ids"][0], result["metadatas"][0], result["distances"][0])
    ]
    return [h for h in hits if h.distance <= max_distance], [h for h in hits if h.distance > max_distance]


def expand_with_neighbors(collection, hit: Hit) -> list[tuple[str, str]]:
    """The hit plus its prev/next chunk from the same section, in reading order."""
    ids = [i for i in (hit.metadata["prev_id"], hit.id, hit.metadata["next_id"]) if i]
    found = collection.get(ids=ids)
    rows = sorted(
        (meta["chunk_index"], id_, text)
        for id_, meta, text in zip(found["ids"], found["metadatas"], found["documents"])
        if meta["section"] == hit.metadata["section"]
    )
    return [(id_, text) for _, id_, text in rows]


def build_context(collection, hits: list[Hit]) -> tuple[str, dict[str, list[str]]]:
    """Numbered context blocks for the prompt, plus each hit's expanded window.

    Returns (context, passages): passages maps hit id -> the chunk texts of
    its window (hit + neighbours), used for citation previews.
    """
    blocks, passages, seen = [], {}, set()
    for number, hit in enumerate(hits, start=1):
        window = expand_with_neighbors(collection, hit)
        passages[hit.id] = [text for _, text in window]
        fresh = [text for id_, text in window if id_ not in seen]
        seen.update(id_ for id_, _ in window)
        if fresh:
            blocks.append(f"[{number}] {hit.location}\n" + "\n".join(fresh))
    return "\n\n".join(blocks), passages
