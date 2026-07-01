# ragas-eval-lab

Module 3, lesson 3-6. Evaluates three RAG configurations against a golden
dataset using RAGAS-style metrics with **Gemini as the judge**.

## Metrics (`app/evaluator.py`)

| Metric | Question it answers |
|---|---|
| faithfulness | Are the answer's claims supported by the retrieved context? |
| answer_relevancy | Does the answer actually address the question? |
| context_precision | Are the retrieved chunks useful? |
| context_recall | Are the reference answer's claims present in the context? |

`RAGASScores.overall` is the mean of the four.

## Configs (`app/rag_pipeline.py` → `make_pipeline`)

- `fixed_embedding` — fixed 500/100 chunks + embedding retrieval
- `sentence_embedding` — sentence (≤300) chunks + embedding retrieval
- `sentence_hybrid` — sentence chunks + BM25/embedding hybrid + cross-encoder rerank

## Setup

```bash
pip install -r requirements.txt
cp .env  # set GEMINI_API_KEY
```

## Run

```bash
python eval/run_eval.py     # 3 configs x 5 questions -> comparison table
python eval/ci_check.py     # sentence_hybrid only; exit 0/1 vs thresholds
pytest tests/ -v            # 6 tests (judge mocked, no network)
```

> Cost note: a full `run_eval` is 75 Gemini calls (5 Q × 3 configs × [1 generate
> + 4 judge]); `ci_check` is 25. The client retries with exponential backoff, so
> it tolerates free-tier rate limits but can take several minutes.

## CI thresholds (`eval/ci_check.py`)

faithfulness ≥ 0.70, relevancy ≥ 0.70, precision ≥ 0.60, recall ≥ 0.60.

## Golden dataset

`eval/golden_dataset.py` — 5 Q&A pairs authored from
`sample_docs/clinical_guidelines.txt` (no explicit list was supplied in the
lesson prompt).
