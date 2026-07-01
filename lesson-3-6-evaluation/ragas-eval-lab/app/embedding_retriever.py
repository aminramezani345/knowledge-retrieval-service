"""Dense (embedding) retrieval over chunk texts."""

import numpy as np

from app.chunker import Chunk


class EmbeddingRetriever:
    """Pre-computes normalized embeddings and ranks by cosine similarity."""

    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.embeddings = np.asarray(embedder.embed_documents([c.text for c in chunks]))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return the top-k (chunk_index, cosine_similarity) pairs."""
        q = np.asarray(self.embedder.embed_query(query))
        sims = self.embeddings @ q  # both are L2-normalized -> dot product == cosine
        order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
        return [(i, float(sims[i])) for i in order[:k]]
