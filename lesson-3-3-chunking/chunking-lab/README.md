# chunking-lab

Module 3, lesson 3-3. A standalone lab comparing document-chunking strategies
for RAG, with metadata and semantic search.

`chunking_lab.py`:
1. **Load + clean** — `clean_text()` re-joins hyphenated line breaks and collapses whitespace.
2. **Three strategies** — `chunk_fixed`, `chunk_overlap`, `chunk_sentence`, compared on count/length/boundaries.
3. **Metadata** — `Chunk` dataclass (chunk_id, source_file, page_number, chunk_index, total_chunks, char_start/end, created_at).
4. **Embedding + search** — embed overlap chunks with `all-MiniLM-L6-v2`, run semantic search.

Input: `sample_docs/clinical_guidelines.txt` (text, not PDF, to avoid download complexity — `pypdf` is installed for the real-PDF variant).

## Setup

```bash
pip install -r requirements.txt
```

First run downloads `all-MiniLM-L6-v2` (~90 MB; cached after lesson 3-2).

## Run

```bash
python chunking_lab.py
pytest tests/ -v
```
