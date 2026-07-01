# embeddings-lab

Module 3, lesson 3-2. A standalone lab (no FastAPI) demonstrating embeddings
from first principles, then with real sentence-transformers vectors.

`embeddings_lab.py` has four sections:
1. **Cosine similarity from scratch** — `dot_product`, `magnitude`,
   `cosine_similarity` in pure Python, tested on 3 handcrafted 3D vectors.
2. **Real embeddings** — `all-MiniLM-L6-v2` over 8 clinical notes (384-dim).
3. **Similarity matrix** — an 8×8 cosine table showing the cardiac notes cluster.
4. **Semantic search** — `find_top_k(query, texts, embeddings, k=3)`.

The pure-Python `cosine_similarity` from Section 1 is reused in Sections 3 & 4.

## Setup

```bash
pip install -r requirements.txt   # sentence-transformers, numpy, pytest
```

First run downloads the `all-MiniLM-L6-v2` model (~90 MB).

## Run

```bash
python embeddings_lab.py     # prints all four sections
pytest tests/ -v             # cosine math + semantic-search tests
```
