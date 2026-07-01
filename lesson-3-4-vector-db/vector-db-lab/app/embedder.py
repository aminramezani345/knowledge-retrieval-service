"""Local sentence-transformers embedder (all-MiniLM-L6-v2, normalized)."""

from functools import lru_cache

import numpy as np

DEFAULT_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    """Load (and cache) a SentenceTransformer model exactly once per name."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class LocalEmbedder:
    """Embeds documents and queries with a local, normalized MiniLM model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name

    @property
    def model(self):
        return _load_model(self.model_name)

    def embed_documents(self, texts) -> np.ndarray:
        """Embed a list of document texts -> (n, dim) float array (L2-normalized)."""
        return self.model.encode(list(texts), normalize_embeddings=True)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string -> (dim,) float array (L2-normalized)."""
        return self.model.encode([text], normalize_embeddings=True)[0]
