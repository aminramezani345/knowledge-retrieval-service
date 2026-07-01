"""CI gate: evaluate the sentence_hybrid config and enforce metric thresholds."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluator import RAGASEvaluator  # noqa: E402
from app.rag_pipeline import make_pipeline  # noqa: E402
from golden_dataset import GOLDEN  # noqa: E402

DOC = ROOT / "sample_docs" / "clinical_guidelines.txt"
SOURCE = "heart_failure_guidelines"

THRESHOLDS = {
    "faithfulness": 0.70,
    "relevancy": 0.70,
    "precision": 0.60,
    "recall": 0.60,
}


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    pipeline = make_pipeline("sentence_hybrid")
    pipeline.index_document(str(DOC), SOURCE)
    evaluator = RAGASEvaluator()

    faith, rel, prec, rec = [], [], [], []
    for item in GOLDEN:
        result = pipeline.ask(item["question"], k=3)
        contexts = [s["text"] for s in result["sources"]]
        scores = evaluator.evaluate(
            item["question"], result["answer"], contexts, item["reference"]
        )
        faith.append(scores.faithfulness)
        rel.append(scores.answer_relevancy)
        prec.append(scores.context_precision)
        rec.append(scores.context_recall)

    actual = {
        "faithfulness": _mean(faith),
        "relevancy": _mean(rel),
        "precision": _mean(prec),
        "recall": _mean(rec),
    }

    print("\nCI quality gate — config: sentence_hybrid")
    print("-" * 48)
    all_pass = True
    for metric, threshold in THRESHOLDS.items():
        value = actual[metric]
        ok = value >= threshold
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(f"  {metric:<14} {value:.2f}  (>= {threshold:.2f})  [{status}]")
    print("-" * 48)
    print("RESULT:", "PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
