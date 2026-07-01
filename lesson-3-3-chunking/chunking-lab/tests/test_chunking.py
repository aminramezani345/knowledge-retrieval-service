"""Tests for the chunking lab.

The text-processing tests are fast. The semantic-search test loads
all-MiniLM-L6-v2 once via a module-scoped fixture.
"""

import pytest

from chunking_lab import (
    build_chunks,
    chunk_fixed,
    chunk_overlap,
    chunk_sentence,
    clean_text,
    embed,
    load_document,
    semantic_search,
)


# --- clean_text ------------------------------------------------------------- #


def test_clean_text_fixes_hyphen_breaks():
    assert clean_text("anti-\ncoagulation") == "anticoagulation"


def test_clean_text_collapses_spaces():
    assert clean_text("too  many   spaces") == "too many spaces"


# --- chunkers --------------------------------------------------------------- #


def test_chunk_fixed_correct_count():
    text = "a" * 1000
    assert len(chunk_fixed(text, chunk_size=200)) == 5


def test_chunk_overlap_has_more_chunks_than_fixed():
    text = "a" * 1000
    fixed = chunk_fixed(text, chunk_size=200)
    overlapped = chunk_overlap(text, chunk_size=200, overlap=40)
    assert len(overlapped) > len(fixed)


def test_chunk_sentence_no_mid_sentence_cuts():
    text = clean_text(load_document())
    chunks = chunk_sentence(text, max_chunk_chars=400, overlap_sentences=1)
    assert chunks
    for chunk in chunks:
        assert chunk[-1] in ".!?", f"chunk does not end on a sentence boundary: {chunk!r}"


# --- metadata --------------------------------------------------------------- #


def test_chunk_metadata_fields_present():
    text = clean_text(load_document())
    chunks = build_chunks(text, source_file="clinical_guidelines.txt")
    assert chunks
    for chunk in chunks:
        assert chunk.chunk_id
        assert chunk.source_file == "clinical_guidelines.txt"
        assert isinstance(chunk.chunk_index, int)


# --- semantic search -------------------------------------------------------- #


@pytest.fixture(scope="module")
def corpus():
    text = clean_text(load_document())
    chunks = build_chunks(text, source_file="clinical_guidelines.txt")
    embeddings = embed([c.text for c in chunks])
    return chunks, embeddings


def test_semantic_search_medication_query(corpus):
    chunks, embeddings = corpus
    results = semantic_search("ACE inhibitors mortality", chunks, embeddings, k=2)
    top_text = results[0][0].text.lower()
    assert ("ace" in top_text) or ("mortality" in top_text) or ("beta-blocker" in top_text)
