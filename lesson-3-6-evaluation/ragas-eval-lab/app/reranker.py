"""Cross-encoder reranking of fused candidates."""

from functools import lru_cache

from app.fusion import HybridSearchResult


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


class Reranker:
    """Scores (query, chunk) pairs with a cross-encoder and re-sorts."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name

    @property
    def model(self):
        return _load_cross_encoder(self.model_name)

    def rerank(
        self, query: str, candidates: list[HybridSearchResult], top_k: int
    ) -> list[HybridSearchResult]:
        """Attach rerank_score to each candidate and return the top_k, best first."""
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
        return ranked[:top_k]
