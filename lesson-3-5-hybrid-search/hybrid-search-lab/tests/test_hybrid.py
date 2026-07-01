"""Hybrid-retrieval tests. Loads MiniLM + cross-encoder once via module fixtures."""

from pathlib import Path

import pytest

from app.bm25_retriever import BM25Retriever
from app.chunker import process_document
from app.embedder import LocalEmbedder
from app.embedding_retriever import EmbeddingRetriever
from app.fusion import HybridSearchResult, reciprocal_rank_fusion
from app.hybrid_retriever import HybridRetriever
from app.reranker import Reranker
from app.tokeniser import tokenise

DOC = Path(__file__).resolve().parent.parent / "sample_docs" / "clinical_guidelines.txt"
MED_TERMS = ("inhibitor", "beta-blocker", "mortality", "ace", "metoprolol")


@pytest.fixture(scope="module")
def chunks():
    return process_document(DOC, "hf", strategy="sentence", chunk_size=300)


@pytest.fixture(scope="module")
def embedder():
    return LocalEmbedder()


@pytest.fixture(scope="module")
def bm25(chunks):
    return BM25Retriever(chunks)


@pytest.fixture(scope="module")
def embedding(chunks, embedder):
    return EmbeddingRetriever(chunks, embedder)


@pytest.fixture(scope="module")
def hybrid(chunks, embedder):
    return HybridRetriever(chunks, embedder, use_reranker=True)


def test_tokenise_lowercases_and_splits():
    assert tokenise("ACE-Inhibitors reduce mortality 34%!") == [
        "ace",
        "inhibitors",
        "reduce",
        "mortality",
        "34",
    ]


def test_bm25_exact_keyword_finds_chunk(bm25, chunks):
    idx, _ = bm25.search("dapagliflozin", 1)[0]
    assert "dapagliflozin" in chunks[idx].text.lower()


def test_embedding_semantic_finds_chunk(embedding, chunks):
    results = embedding.search("heart medications", 3)
    texts = " ".join(chunks[idx].text.lower() for idx, _ in results)
    assert any(term in texts for term in MED_TERMS)


def test_rrf_boosts_overlap():
    # idx 1 appears in both lists; idx 2 and idx 3 each appear in only one.
    bm25_results = [(1, 9.0), (2, 5.0)]
    embedding_results = [(1, 0.8), (3, 0.4)]
    fused = dict(reciprocal_rank_fusion(bm25_results, embedding_results, alpha=0.5))
    assert fused[1] > fused[2]
    assert fused[1] > fused[3]


def test_reranker_returns_top_k():
    candidates = [
        HybridSearchResult(text=t, source_file="hf", page_number=1, chunk_index=i)
        for i, t in enumerate(
            [
                "ICD implantation is recommended for patients with EF < 35%.",
                "ACE inhibitors reduce mortality in heart failure.",
                "Patients should be monitored every 3-6 months.",
                "SGLT2 inhibitors reduce hospitalisation by 25%.",
                "Echocardiography is the key diagnostic tool.",
            ]
        )
    ]
    out = Reranker().rerank("When should an ICD be implanted?", candidates, top_k=3)
    assert len(out) == 3
    assert all(c.rerank_score is not None for c in out)


def test_hybrid_search_returns_k_results(hybrid):
    results = hybrid.search("heart failure treatment", k=3, candidate_pool=10)
    assert len(results) == 3


def test_hybrid_icd_query(hybrid):
    results = hybrid.search("ICD implantation EF 35", k=3, candidate_pool=10)
    top = results[0].text.lower()
    assert ("icd" in top) or ("implantation" in top) or ("ef" in top)
