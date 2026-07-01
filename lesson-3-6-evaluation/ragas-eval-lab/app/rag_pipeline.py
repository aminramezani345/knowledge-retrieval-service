"""Configurable RAG pipeline: chunker + embedder + retriever + Gemini generation."""

from app.chunker import process_document
from app.embedder import LocalEmbedder
from app.embedding_retriever import EmbeddingRetriever
from app.hybrid_retriever import HybridRetriever
from app.llm_utils import generate_with_retry, get_llm

GEN_MODEL = "gemini-2.5-flash"


def _build_prompt(question: str, contexts: list[str]) -> str:
    block = "\n\n".join(contexts)
    return (
        "Answer the question using ONLY the provided context. "
        "Be concise and cite the source for each claim.\n\n"
        f"Context:\n{block}\n\nQuestion: {question}\nAnswer:"
    )


class RagPipeline:
    """One RAG configuration: chunking strategy + retriever + generation."""

    def __init__(
        self,
        strategy: str,
        chunk_size: int,
        retriever_kind: str,
        overlap: int = 100,
        use_reranker: bool = True,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.retriever_kind = retriever_kind
        self.use_reranker = use_reranker
        self.embedder = LocalEmbedder()
        self.chunks = []
        self.retriever = None

    def index_document(self, file_path: str, source_name: str) -> int:
        self.chunks = process_document(
            file_path, source_name, strategy=self.strategy, chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        if self.retriever_kind == "hybrid":
            self.retriever = HybridRetriever(
                self.chunks, self.embedder, use_reranker=self.use_reranker
            )
        else:
            self.retriever = EmbeddingRetriever(self.chunks, self.embedder)
        return len(self.chunks)

    def _retrieve(self, question: str, k: int) -> list[dict]:
        if self.retriever_kind == "hybrid":
            results = self.retriever.search(question, k=k, candidate_pool=10)
            return [
                {
                    "text": r.text,
                    "source_file": r.source_file,
                    "page_number": r.page_number,
                    "chunk_index": r.chunk_index,
                    "score": r.rerank_score if r.rerank_score is not None else r.rrf_score,
                }
                for r in results
            ]
        hits = self.retriever.search(question, k)
        out = []
        for idx, score in hits:
            c = self.chunks[idx]
            out.append(
                {
                    "text": c.text,
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "score": float(score),
                }
            )
        return out

    def ask(self, question: str, k: int = 3) -> dict:
        sources = self._retrieve(question, k)
        if not sources:
            answer = "No relevant context was found in the indexed documents."
        else:
            contexts = [
                f"{s['text']} (Source: {s['source_file']}, page {s['page_number']})"
                for s in sources
            ]
            prompt = _build_prompt(question, contexts)
            try:
                response = generate_with_retry(get_llm(GEN_MODEL), prompt)
                answer = (response.text or "").strip()
            except Exception as exc:
                answer = f"[answer generation unavailable: {type(exc).__name__}: {exc}]"
        return {"answer": answer, "sources": sources, "chunks_used": len(sources)}


def make_pipeline(config: str) -> RagPipeline:
    """Factory for the three evaluated configurations."""
    configs = {
        "fixed_embedding": dict(strategy="fixed", chunk_size=500, overlap=100, retriever_kind="embedding"),
        "sentence_embedding": dict(strategy="sentence", chunk_size=300, retriever_kind="embedding"),
        "sentence_hybrid": dict(strategy="sentence", chunk_size=300, retriever_kind="hybrid", use_reranker=True),
    }
    if config not in configs:
        raise ValueError(f"Unknown config: {config!r}. Choose from {list(configs)}.")
    return RagPipeline(**configs[config])
