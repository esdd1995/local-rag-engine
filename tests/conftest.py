"""Shared test doubles. No Ollama, no embedding model, no disk database."""

import pytest


class FakeCollection:
    """Just enough of a Chroma collection: query() returns preset distances."""

    chunks = {
        "hb.docx#0": ({"source": "hb.docx", "section": "Leave", "chunk_index": 0,
                       "prev_id": "", "next_id": "hb.docx#1"}, "[hb.docx > Leave]\n25 days per year."),
        "hb.docx#1": ({"source": "hb.docx", "section": "Leave", "chunk_index": 1,
                       "prev_id": "hb.docx#0", "next_id": "hb.docx#2"}, "[hb.docx > Leave]\nAsk 2 weeks ahead."),
        "hb.docx#2": ({"source": "hb.docx", "section": "Travel", "chunk_index": 2,
                       "prev_id": "hb.docx#1", "next_id": ""}, "[hb.docx > Travel]\nBook trains."),
        # the same footer printed on two pages
        "f.pdf#0": ({"source": "f.pdf", "section": "page 1", "chunk_index": 0,
                     "prev_id": "", "next_id": ""}, "[f.pdf > page 1]\nCall  us on 555."),
        "f.pdf#1": ({"source": "f.pdf", "section": "page 2", "chunk_index": 1,
                     "prev_id": "", "next_id": ""}, "[f.pdf > page 2]\ncall us on 555."),
    }

    def __init__(self, distances: dict[str, float]):
        self.distances = distances          # id -> distance, in result order

    def count(self):
        return len(self.chunks)

    def query(self, query_texts, n_results):
        ids = list(self.distances)[:n_results]
        return {"ids": [ids], "metadatas": [[self.chunks[i][0] for i in ids]],
                "distances": [[self.distances[i] for i in ids]]}

    def get(self, ids):
        return {"ids": ids, "metadatas": [self.chunks[i][0] for i in ids],
                "documents": [self.chunks[i][1] for i in ids]}


@pytest.fixture
def fake_collection():
    return FakeCollection
