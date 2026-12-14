"""Retrieval: similarity search with a distance threshold, then context expansion.

1. Dense retrieval: top-k nearest chunks by cosine distance.
2. Threshold: drop hits farther than `max_distance`. A vector store always
   returns k results, even for questions the corpus knows nothing about;
   without a cutoff the LLM would be handed noise.
3. Context expansion ("small-to-big"): each kept hit is widened with its
   previous and next chunk from the same section, following the links the
   chunker stored.
4. Merge and deduplicate: hits whose windows overlap (typically neighbouring
   chunks of the same passage) become ONE source, and chunk text that
   already appeared in an earlier source is not repeated. So every [n] the
   model can cite is a distinct piece of evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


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


@dataclass
class Source:
    """One citable piece of evidence: one or more merged hits and their window."""

    hits: list[Hit]                                   # best (closest) first
    chunks: list[tuple[str, str]] = field(default_factory=list)   # (id, text), reading order

    @property
    def best(self) -> Hit:
        return self.hits[0]

    @property
    def distance(self) -> float:
        return self.best.distance

    @property
    def location(self) -> str:
        return self.best.location

    @property
    def metadata(self) -> dict:
        return self.best.metadata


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


def _fingerprint(text: str) -> str:
    """Chunk body without its breadcrumb, lower-cased, whitespace collapsed.
    Two chunks with the same fingerprint say the same thing (e.g. a footer
    or disclaimer repeated on every page)."""
    first, _, rest = text.partition("\n")
    body = rest if first.startswith("[") and rest else text
    return re.sub(r"\s+", " ", body).strip().lower()


def _chunk_order(chunk_id: str) -> int:
    return int(chunk_id.rsplit("#", 1)[1])


def merge_hits(collection, hits: list[Hit]) -> list[Source]:
    """Group hits into distinct sources (ordered by best distance).

    * Hits whose expanded windows share a chunk are merged into one source,
      with the union of their windows, so overlapping passages aren't cited twice.
    * A chunk whose text was already used by an earlier source is dropped;
      a source left with nothing new is dropped entirely.
    """
    sources: list[Source] = []
    windows: list[dict[str, str]] = []                # parallel to sources: id -> text
    for hit in sorted(hits, key=lambda h: h.distance):
        window = dict(expand_with_neighbors(collection, hit))
        for source, ids in zip(sources, windows):
            if ids.keys() & window.keys():
                source.hits.append(hit)
                ids.update(window)
                break
        else:
            sources.append(Source([hit]))
            windows.append(window)

    seen_ids, seen_text, distinct = set(), set(), []
    for source, ids in zip(sources, windows):
        for id_ in sorted(ids, key=_chunk_order):
            fp = _fingerprint(ids[id_])
            if id_ in seen_ids or fp in seen_text:
                continue
            seen_ids.add(id_)
            seen_text.add(fp)
            source.chunks.append((id_, ids[id_]))
        if source.chunks:
            distinct.append(source)
    return distinct


def build_context(sources: list[Source]) -> str:
    """Numbered context blocks for the prompt; [n] matches the n-th source."""
    return "\n\n".join(
        f"[{number}] {source.location}\n" + "\n".join(text for _, text in source.chunks)
        for number, source in enumerate(sources, start=1)
    )
