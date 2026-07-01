# hybrid-search-lab

Module 3, lesson 3-5. A hybrid retrieval pipeline: **BM25 (lexical) + embeddings
(dense) → Reciprocal Rank Fusion → cross-encoder reranking.**

```
app/
├── tokeniser.py           # tokenise() — lowercase alphanumeric tokens
├── chunker.py             # clean_text, chunk_fixed_overlap, chunk_by_sentences, process_document
├── embedder.py            # LocalEmbedder (all-MiniLM-L6-v2, normalized)
├── bm25_retriever.py      # BM25Retriever (rank-bm25 Okapi)
├── embedding_retriever.py # EmbeddingRetriever (cosine over precomputed embeddings)
├── fusion.py              # reciprocal_rank_fusion + HybridSearchResult
├── reranker.py            # Reranker (cross-encoder/ms-marco-MiniLM-L-6-v2)
└── hybrid_retriever.py    # HybridRetriever — fuse then rerank
comparison_demo.py         # BM25 vs embedding vs hybrid+rerank, 4 queries
sample_docs/clinical_guidelines.txt
tests/test_hybrid.py
```

## Setup

```bash
pip install -r requirements.txt
```

First run downloads `all-MiniLM-L6-v2` (~90 MB) and the cross-encoder
`ms-marco-MiniLM-L-6-v2` (~80 MB).

## Run

```bash
python comparison_demo.py
pytest tests/ -v
```

### Why hybrid

- **BM25** nails exact keywords (drug names like *dapagliflozin*) that dense
  embeddings can blur.
- **Embeddings** catch paraphrase/semantics that lexical match misses.
- **RRF** fuses both ranked lists (overlap rewarded); the **cross-encoder**
  reranks the fused candidates by judging (query, chunk) pairs jointly.
