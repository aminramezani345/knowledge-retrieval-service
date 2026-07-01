"""RAG pipeline: embedder + vector store + grounded Gemini answer generation."""

from __future__ import annotations

import os
from functools import lru_cache

import google.generativeai as genai
from dotenv import load_dotenv

from app.chunker import process_document
from app.embedder import LocalEmbedder
from app.vector_store import RetrievedChunk, VectorStore

GEN_MODEL = "gemini-2.5-flash"


@lru_cache(maxsize=1)
def _get_gen_model(model_name: str = GEN_MODEL):
    """Lazily configure Gemini and return a generative model (cached)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for answer generation.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def _build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Grounded, citation-requiring prompt built from retrieved context."""
    context = "\n\n".join(
        f"{rc.text} (Source: {rc.source_file}, page {rc.page_number})" for rc in chunks
    )
    return (
        "Answer this question using ONLY the provided context. "
        "Cite the source for each claim.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


class RAGPipeline:
    """Indexes documents and answers questions over them via retrieval + Gemini."""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "clinical",
        chunk_size: int = 500,
        overlap: int = 100,
        embedder: LocalEmbedder | None = None,
    ):
        self.embedder = embedder or LocalEmbedder()
        self.vector_store = VectorStore(persist_dir, collection_name)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_document(
        self,
        file_path: str,
        source_name: str,
        strategy: str = "fixed",
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> int:
        """Chunk, embed, and store a document. Returns the number of chunks indexed."""
        chunks = process_document(
            file_path,
            source_name,
            strategy=strategy,
            chunk_size=chunk_size or self.chunk_size,
            overlap=self.overlap if overlap is None else overlap,
        )
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)
        return len(chunks)

    def search(
        self, query: str, k: int = 5, source_filter: str | None = None
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k retrieved chunks."""
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.query(query_vec, k=k, source_filter=source_filter)

    def ask(self, question: str, k: int = 3, source_filter: str | None = None) -> dict:
        """Retrieve the top-k chunks and have Gemini answer, grounded in them."""
        retrieved = self.search(question, k=k, source_filter=source_filter)

        if not retrieved:
            answer = "No relevant context was found in the indexed documents."
        else:
            prompt = _build_prompt(question, retrieved)
            try:
                response = _get_gen_model().generate_content(prompt)
                answer = (response.text or "").strip()
            except Exception as exc:  # generation must not crash the pipeline
                answer = f"[answer generation unavailable: {type(exc).__name__}: {exc}]"

        return {
            "question": question,
            "answer": answer,
            "sources": [rc.metadata() for rc in retrieved],
            "chunks_used": len(retrieved),
        }
