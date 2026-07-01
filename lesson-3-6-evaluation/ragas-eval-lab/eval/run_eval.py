"""Evaluate all 3 pipeline configs against the golden dataset and print a table."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluator import RAGASEvaluator  # noqa: E402
from app.rag_pipeline import make_pipeline  # noqa: E402
from golden_dataset import GOLDEN  # noqa: E402

DOC = ROOT / "sample_docs" / "clinical_guidelines.txt"
SOURCE = "heart_failure_guidelines"
CONFIGS = ["fixed_embedding", "sentence_embedding", "sentence_hybrid"]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_config(config: str, evaluator: RAGASEvaluator) -> dict:
    pipeline = make_pipeline(config)
    n = pipeline.index_document(str(DOC), SOURCE)
    print(f"  [{config}] indexed {n} chunks; evaluating {len(GOLDEN)} questions...")

    faith, rel, prec, rec = [], [], [], []
    for item in GOLDEN:
        try:
            result = pipeline.ask(item["question"], k=3)
            contexts = [s["text"] for s in result["sources"]]
            scores = evaluator.evaluate(
                item["question"], result["answer"], contexts, item["reference"]
            )
            faith.append(scores.faithfulness)
            rel.append(scores.answer_relevancy)
            prec.append(scores.context_precision)
            rec.append(scores.context_recall)
        except Exception as exc:  # keep going if one question is rate-limited
            print(f"    ! skipped a question ({type(exc).__name__}: {exc})")

    means = {
        "faithfulness": _mean(faith),
        "relevancy": _mean(rel),
        "precision": _mean(prec),
        "recall": _mean(rec),
    }
    means["overall"] = _mean(list(means.values()))
    means["evaluated"] = len(faith)
    return means


def main() -> None:
    evaluator = RAGASEvaluator()
    rows = {cfg: evaluate_config(cfg, evaluator) for cfg in CONFIGS}

    header = f"\n{'Config':<22}{'Faithfulness':>13}{'Relevancy':>11}{'Precision':>11}{'Recall':>8}{'Overall':>9}"
    print(header)
    print("-" * len(header.strip()))
    for cfg in CONFIGS:
        m = rows[cfg]
        print(
            f"{cfg:<22}{m['faithfulness']:>13.2f}{m['relevancy']:>11.2f}"
            f"{m['precision']:>11.2f}{m['recall']:>8.2f}{m['overall']:>9.2f}"
        )
    print("\n(scores are means over evaluated golden questions per config)")


if __name__ == "__main__":
    main()
