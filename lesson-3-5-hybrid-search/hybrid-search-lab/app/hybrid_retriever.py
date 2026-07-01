"""Hybrid retrieval: BM25 + embeddings -> RRF fusion -> optional reranking."""

from app.bm25_retriever import BM25Retriever
from app.chunker import Chunk
from app.embedding_retriever import EmbeddingRetriever
from app.fusion import HybridSearchResult, reciprocal_rank_fusion
from app.reranker import Reranker


class HybridRetriever:
    """Combines lexical + dense retrieval, fuses with RRF, then reranks."""

    def __init__(self, chunks: list[Chunk], embedder, use_reranker: bool = True):
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.embedding = EmbeddingRetriever(chunks, embedder)
        self.use_reranker = use_reranker
        self.reranker = Reranker() if use_reranker else None

    def search(
        self, query: str, k: int = 5, candidate_pool: int = 20, alpha: float = 0.5
    ) -> list[HybridSearchResult]:
        """Retrieve `candidate_pool` from each retriever, fuse, then return top-k."""
        bm25_results = self.bm25.search(query, candidate_pool)
        embedding_results = self.embedding.search(query, candidate_pool)

        bm25_rank = {idx: rank for rank, (idx, _) in enumerate(bm25_results, start=1)}
        embed_rank = {idx: rank for rank, (idx, _) in enumerate(embedding_results, start=1)}

        fused = reciprocal_rank_fusion(bm25_results, embedding_results, alpha=alpha)

        candidates = [
            HybridSearchResult(
                text=self.chunks[idx].text,
                source_file=self.chunks[idx].source_file,
                page_number=self.chunks[idx].page_number,
                chunk_index=self.chunks[idx].chunk_index,
                bm25_rank=bm25_rank.get(idx),
                embedding_rank=embed_rank.get(idx),
                rrf_score=rrf_score,
            )
            for idx, rrf_score in fused[:candidate_pool]
        ]

        if self.use_reranker and candidates:
            return self.reranker.rerank(query, candidates, top_k=k)
        return candidates[:k]
