"""RAGPipeline tests — real embedder + Chroma over the sample document."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.rag_pipeline import RAGPipeline
from app.vector_store import RetrievedChunk

DOC = Path(__file__).resolve().parent.parent / "sample_docs" / "clinical_guidelines.txt"


def _mock_gen_model(answer: str = "Generated answer (mocked)."):
    """A Gemini model whose generate_content() returns a fixed answer."""
    model = MagicMock()
    model.generate_content.return_value = MagicMock(text=answer)
    return model


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    persist = tmp_path_factory.mktemp("chroma")
    p = RAGPipeline(persist_dir=str(persist), collection_name="test_clinical")
    p.index_document(str(DOC), "heart_failure_guidelines")
    return p


def test_index_document_returns_chunk_count(tmp_path):
    p = RAGPipeline(persist_dir=str(tmp_path), collection_name="idx")
    n = p.index_document(str(DOC), "hf")
    assert isinstance(n, int)
    assert n > 0


def test_search_returns_retrieved_chunks(pipeline):
    results = pipeline.search("heart failure treatment", k=3)
    assert isinstance(results, list)
    assert all(isinstance(r, RetrievedChunk) for r in results)


def test_ask_returns_dict_with_required_keys(pipeline):
    with patch("app.rag_pipeline._get_gen_model", return_value=_mock_gen_model()):
        result = pipeline.ask("How is heart failure diagnosed?", k=3)
    for key in ("question", "answer", "sources", "chunks_used"):
        assert key in result


def test_ask_medication_query_finds_relevant_chunk(pipeline):
    # Generation is mocked; this asserts on retrieval (the sources), not the answer.
    with patch("app.rag_pipeline._get_gen_model", return_value=_mock_gen_model()):
        result = pipeline.ask("ACE inhibitors", k=3)
    joined = " ".join(s["text"].lower() for s in result["sources"])
    assert ("ace" in joined) or ("mortality" in joined) or ("beta-blocker" in joined)
