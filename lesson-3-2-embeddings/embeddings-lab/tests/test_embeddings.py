"""Tests for the embeddings lab.

The cosine-similarity tests are pure math (fast). The find_top_k tests load
all-MiniLM-L6-v2 once via a module-scoped fixture (downloads on first run).
"""

import pytest

from embeddings_lab import (
    CLINICAL_TEXTS,
    cosine_similarity,
    embed,
    find_top_k,
)

CARDIAC_TEXTS = set(CLINICAL_TEXTS[:4])  # texts 1–4 are the cardiac notes


# --- Section 1: pure-math cosine similarity --------------------------------- #


def test_cosine_similarity_identical_vectors():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    assert cosine_similarity([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)


def test_cosine_similarity_opposite():
    assert cosine_similarity([1, 0, 0], [-1, 0, 0]) == pytest.approx(-1.0)


# --- Section 4: semantic search (needs real embeddings) --------------------- #


@pytest.fixture(scope="module")
def corpus_embeddings():
    """Embed the clinical corpus once for the search tests."""
    return embed(CLINICAL_TEXTS)


def test_find_top_k_returns_k_results(corpus_embeddings):
    results = find_top_k("chest pain", CLINICAL_TEXTS, corpus_embeddings, k=3)
    assert len(results) == 3
    # Each result is a (text, score) pair.
    for text, score in results:
        assert text in CLINICAL_TEXTS
        assert -1.0 <= score <= 1.0


def test_cardiac_query_retrieves_cardiac_texts(corpus_embeddings):
    results = find_top_k("chest pain cardiac", CLINICAL_TEXTS, corpus_embeddings, k=3)
    top_text, _ = results[0]
    assert top_text in CARDIAC_TEXTS
