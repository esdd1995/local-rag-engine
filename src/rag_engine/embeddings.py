"""Embedding model.

Uses Chroma's built-in ONNX build of sentence-transformers/all-MiniLM-L6-v2
(384 dimensions, runs on CPU, ~80 MB download on first use). It is small and
fast, which suits a laptop. To try a stronger model, return a different
Chroma EmbeddingFunction here and re-ingest: vectors from two models are not
comparable, so the collection must be rebuilt.
"""

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_function():
    return DefaultEmbeddingFunction()
