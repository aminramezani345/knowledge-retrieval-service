"""Compare BM25 vs embedding vs hybrid+rerank retrieval, side by side."""

from pathlib import Path

from app.bm25_retriever import BM25Retriever
from app.chunker import process_document
from app.embedding_retriever import EmbeddingRetriever
from app.embedder import LocalEmbedder
from app.hybrid_retriever import HybridRetriever

BASE = Path(__file__).parent
DOC_PATH = BASE / "sample_docs" / "clinical_guidelines.txt"
SOURCE_NAME = "heart_failure_guidelines"

QUERIES = [
    "SGLT2 inhibitors dapagliflozin",
    "When should ICD be implanted?",
    "How often should patients be monitored?",
    "ACE inhibitors mortality reduction",
]


def _preview(text: str, n: int = 100) -> str:
    text = " ".join(text.split())
    return (text[:n] + "…") if len(text) > n else text


def main() -> None:
    chunks = process_document(DOC_PATH, SOURCE_NAME, strategy="sentence", chunk_size=300)
    embedder = LocalEmbedder()

    bm25 = BM25Retriever(chunks)
    embedding = EmbeddingRetriever(chunks, embedder)
    hybrid = HybridRetriever(chunks, embedder, use_reranker=True)

    print(f"Indexed {len(chunks)} chunks (strategy=sentence, chunk_size=300)\n")

    for query in QUERIES:
        print("#" * 78)
        print(f"QUERY: {query!r}")
        print("#" * 78)

        print("\n  A) BM25 only (top 3):")
        for rank, (idx, score) in enumerate(bm25.search(query, 3), 1):
            print(f"     bm25_rank={rank}  bm25_score={score:5.2f}  | {_preview(chunks[idx].text)}")

        print("\n  B) Embedding only (top 3):")
        for rank, (idx, score) in enumerate(embedding.search(query, 3), 1):
            print(f"     emb_rank={rank}   cos_sim={score:5.3f}    | {_preview(chunks[idx].text)}")

        print("\n  C) Hybrid + reranking (top 3):")
        for rank, r in enumerate(hybrid.search(query, k=3, candidate_pool=10), 1):
            print(
                f"     #{rank}  bm25_rank={str(r.bm25_rank):>2}  emb_rank={str(r.embedding_rank):>2}  "
                f"rrf={r.rrf_score:.4f}  rerank={r.rerank_score:+.3f}"
            )
            print(f"          | {_preview(r.text)}")
        print()


if __name__ == "__main__":
    main()
