"""Demo: index the heart-failure guidelines and answer 4 questions via RAG."""

from pathlib import Path

from app.rag_pipeline import RAGPipeline

BASE = Path(__file__).parent
DOC_PATH = BASE / "sample_docs" / "clinical_guidelines.txt"
SOURCE_NAME = "heart_failure_guidelines"

QUERIES = [
    "What medications reduce mortality in heart failure?",
    "When should ICD be implanted?",
    "How often should heart failure patients be monitored?",
    "What is the role of SGLT2 inhibitors?",
]


def _preview(text: str, n: int = 200) -> str:
    text = " ".join(text.split())
    return (text[:n] + "…") if len(text) > n else text


def main() -> None:
    pipeline = RAGPipeline(
        persist_dir=str(BASE / "chroma_db"), collection_name="clinical"
    )

    # Idempotent: clear any previously-indexed copy before re-indexing.
    pipeline.vector_store.delete_document(SOURCE_NAME)
    n = pipeline.index_document(
        str(DOC_PATH), SOURCE_NAME, strategy="sentence", chunk_size=300
    )
    print(f"Indexed {n} chunks (strategy=sentence, chunk_size=300)")

    for query in QUERIES:
        result = pipeline.ask(query, k=3)
        print("\n" + "=" * 74)
        print(f"Q: {result['question']}")
        print("=" * 74)
        print(f"  chunks_used: {result['chunks_used']}")
        print("  top 2 source chunks:")
        for rank, src in enumerate(result["sources"][:2], 1):
            print(f"    {rank}. [{src['chunk_id']}] similarity={src['similarity']:.3f}")
            print(f"       {_preview(src['text'], 140)}")
        print("  assembled answer:")
        print(f"    {_preview(result['answer'], 320)}")


if __name__ == "__main__":
    main()
