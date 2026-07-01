"""VectorStore tests — synthetic embeddings, no model required (fast)."""

import numpy as np

from app.chunker import Chunk
from app.vector_store import VectorStore


def _store(tmp_path, name="test"):
    return VectorStore(persist_dir=str(tmp_path), collection_name=name)


def _chunks(n, source="doc1.txt"):
    return [
        Chunk(chunk_id=f"c{i}", source_file=source, chunk_index=i, text=f"chunk number {i}")
        for i in range(n)
    ]


def _orthonormal(n):
    """n orthonormal vectors of dim n (cosine sim 1.0 to self, 0.0 to others)."""
    return np.eye(n, dtype=float)


def test_add_and_count(tmp_path):
    store = _store(tmp_path)
    store.add_chunks(_chunks(3), _orthonormal(3))
    assert store.count() == 3


def test_query_returns_results(tmp_path):
    store = _store(tmp_path)
    store.add_chunks(_chunks(3), _orthonormal(3))
    results = store.query(np.array([1.0, 0.0, 0.0]), k=5, min_similarity=0.0)
    assert isinstance(results, list)
    assert len(results) > 0


def test_query_respects_k(tmp_path):
    store = _store(tmp_path)
    store.add_chunks(_chunks(5), _orthonormal(5))
    results = store.query(np.array([1.0, 0, 0, 0, 0]), k=2, min_similarity=0.0)
    assert len(results) <= 2


def test_delete_document(tmp_path):
    store = _store(tmp_path)
    store.add_chunks(_chunks(3, source="doc1.txt"), _orthonormal(3))
    assert store.count() == 3
    store.delete_document("doc1.txt")
    assert store.count() == 0


def test_distance_to_similarity():
    assert VectorStore.distance_to_similarity(0.0) == 1.0
    assert VectorStore.distance_to_similarity(1.0) == 0.0


def test_min_similarity_filter(tmp_path):
    store = _store(tmp_path)
    store.add_chunks(_chunks(3), _orthonormal(3))
    # Only the exactly-aligned vector clears a 0.99 threshold.
    results = store.query(np.array([1.0, 0.0, 0.0]), k=5, min_similarity=0.99)
    assert len(results) < 3
