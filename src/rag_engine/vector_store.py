"""Vector store: ChromaDB, persisted on disk, cosine distance."""

from __future__ import annotations

import chromadb

from .chunking import chunk_documents, chunk_id
from .config import Settings
from .document_loaders import Document
from .embeddings import get_embedding_function


def open_collection(settings: Settings):
    client = chromadb.PersistentClient(path=str(settings.db_path))
    return client.get_or_create_collection(
        name=settings.collection,
        embedding_function=get_embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_documents(collection, documents: list[Document], chunk_size: int) -> int:
    """Chunk, embed and upsert. Idempotent: re-running replaces a file's chunks.

    Old chunks of each file are deleted first, otherwise a file that got
    shorter would leave stale chunks behind. Returns the number of chunks.
    """
    chunks = chunk_documents(documents, chunk_size)
    if not chunks:
        return 0
    for source in {c.metadata["source"] for c in chunks}:
        collection.delete(where={"source": source})
    collection.upsert(
        ids=[chunk_id(c.metadata["source"], c.metadata["chunk_index"]) for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    return len(chunks)


def reset_collection(collection) -> None:
    """Remove every chunk. Needed when files were deleted or renamed, because
    index_documents only replaces chunks of the files it is given."""
    ids = collection.get(include=[])["ids"]
    if ids:
        collection.delete(ids=ids)


def get_section(collection, source: str, section: str) -> list[str]:
    """Every chunk of one section of one file, in reading order."""
    found = collection.get(where={"$and": [{"source": source}, {"section": section}]})
    pairs = sorted(zip(found["metadatas"], found["documents"]), key=lambda p: p[0]["chunk_index"])
    return [text for _, text in pairs]
