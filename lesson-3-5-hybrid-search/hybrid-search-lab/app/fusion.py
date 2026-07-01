"""Reciprocal Rank Fusion (RRF) and the combined search-result type."""

from dataclasses import dataclass


@dataclass
class HybridSearchResult:
    """A candidate carried through fusion + reranking, with provenance."""

    text: str
    source_file: str
    page_number: int
    chunk_index: int
    bm25_rank: int | None = None
    embedding_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


def reciprocal_rank_fusion(
    bm25_results: list[tuple[int, float]],
    embedding_results: list[tuple[int, float]],
    k: int = 60,
    alpha: float = 0.5,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists by RRF.

    Each list contributes weight / (k + rank) for its members (rank is 1-based).
    `alpha` weights BM25 vs embeddings (0.5 = equal). A chunk that appears in
    BOTH lists accumulates from both, so overlap is rewarded.

    Returns (chunk_index, rrf_score) pairs sorted by score, highest first.
    """
    scores: dict[int, float] = {}
    for rank, (idx, _) in enumerate(bm25_results, start=1):
        scores[idx] = scores.get(idx, 0.0) + alpha * (1.0 / (k + rank))
    for rank, (idx, _) in enumerate(embedding_results, start=1):
        scores[idx] = scores.get(idx, 0.0) + (1.0 - alpha) * (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
