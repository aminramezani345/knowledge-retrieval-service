"""ChromaDB-backed vector store with cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from app.chunker import Chunk


@dataclass
class RetrievedChunk:
    """A chunk returned from a similarity query, with its score + metadata."""

    chunk_id: str
    text: str
    source_file: str
    chunk_index: int
    similarity: float
    page_number: int = 1

    def metadata(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "similarity": round(self.similarity, 4),
            "text": self.text,
        }


class VectorStore:
    """Thin wrapper over a persistent Chroma collection (cosine space)."""

    def __init__(self, persist_dir: str, collection_name: str):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # cosine space -> distance = 1 - cosine_similarity
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def distance_to_similarity(distance: float) -> float:
        """Cosine distance -> similarity. 0.0 -> 1.0, 1.0 -> 0.0."""
        return 1.0 - float(distance)

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Insert chunks + their embeddings into the collection."""
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=np.asarray(embeddings).tolist(),
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source_file": c.source_file,
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "total_chunks": c.total_chunks,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "created_at": c.created_at,
                }
                for c in chunks
            ],
        )

    def query(
        self,
        query_vec: np.ndarray,
        k: int = 5,
        source_filter: str | None = None,
        min_similarity: float = 0.3,
    ) -> list[RetrievedChunk]:
        """Return up to k RetrievedChunks above `min_similarity`, newest-first by score."""
        where = {"source_file": source_filter} if source_filter else None
        result = self.collection.query(
            query_embeddings=[np.asarray(query_vec).tolist()],
            n_results=k,
            where=where,
        )

        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        retrieved = []
        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            similarity = self.distance_to_similarity(dist)
            if similarity < min_similarity:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    source_file=meta.get("source_file", ""),
                    chunk_index=meta.get("chunk_index", -1),
                    similarity=similarity,
                    page_number=meta.get("page_number", 1),
                )
            )
        return retrieved

    def delete_document(self, source_file: str) -> None:
        """Delete every chunk belonging to a source document."""
        self.collection.delete(where={"source_file": source_file})

    def count(self) -> int:
        return self.collection.count()
