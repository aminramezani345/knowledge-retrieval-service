"""BM25 (lexical) retrieval over chunk texts."""

from rank_bm25 import BM25Okapi

from app.chunker import Chunk
from app.tokeniser import tokenise


class BM25Retriever:
    """Okapi BM25 index built from chunk texts."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._corpus_tokens = [tokenise(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self._corpus_tokens)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return the top-k (chunk_index, bm25_score) pairs, highest score first."""
        scores = self.bm25.get_scores(tokenise(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, float(scores[i])) for i in order[:k]]
