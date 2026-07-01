# vector-db-lab

Module 3, lesson 3-4. A complete RAG pipeline backed by **ChromaDB** (persistent,
cosine space) with a local MiniLM embedder.

```
app/
├── embedder.py       # LocalEmbedder (all-MiniLM-L6-v2, normalize_embeddings=True, @lru_cache)
├── chunker.py        # clean_text, chunk_fixed_overlap, load_text_file, process_document -> [Chunk]
├── vector_store.py   # VectorStore over chromadb.PersistentClient + RetrievedChunk
└── rag_pipeline.py   # RAGPipeline: index_document / search / ask
rag_demo.py           # index the guidelines, answer 4 questions
sample_docs/clinical_guidelines.txt
tests/                # test_vector_store.py (synthetic), test_rag_pipeline.py (real)
```

Retrieval only — `ask()` assembles an extractive answer by joining the top
chunks (no generative LLM in this lesson).

## Setup

```bash
pip install -r requirements.txt
```

First run downloads `all-MiniLM-L6-v2` (~90 MB; cached from earlier lessons).

## Run

```bash
python rag_demo.py     # prints "Indexed N chunks" + 4 answered queries
pytest tests/ -v       # 10 tests
```

Chroma persists to `./chroma_db/`. `rag_demo.py` deletes its document before
re-indexing, so it is safe to run repeatedly.
