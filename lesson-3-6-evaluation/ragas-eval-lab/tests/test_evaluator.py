"""Evaluator tests — Gemini judge is mocked via an injected fake model."""

from unittest.mock import MagicMock

from app.evaluator import RAGASEvaluator, RAGASScores


def _evaluator_returning(json_text: str) -> RAGASEvaluator:
    """A RAGASEvaluator whose judge model always returns the given JSON text."""
    fake = MagicMock()
    fake.generate_content.return_value = MagicMock(text=json_text)
    return RAGASEvaluator(model=fake)


def test_faithfulness_all_supported():
    ev = _evaluator_returning(
        '{"verdicts": [{"claim": "a", "supported": true}, {"claim": "b", "supported": true}]}'
    )
    assert ev._faithfulness("answer", ["context"]) == 1.0


def test_faithfulness_none_supported():
    ev = _evaluator_returning(
        '{"verdicts": [{"claim": "a", "supported": false}, {"claim": "b", "supported": false}]}'
    )
    assert ev._faithfulness("answer", ["context"]) == 0.0


def test_context_precision_all_useful():
    ev = _evaluator_returning('{"verdicts": [{"useful": true}, {"useful": true}]}')
    assert ev._context_precision("question", ["c1", "c2"]) == 1.0


def test_context_precision_none_useful():
    ev = _evaluator_returning('{"verdicts": [{"useful": false}, {"useful": false}]}')
    assert ev._context_precision("question", ["c1", "c2"]) == 0.0


def test_context_recall_all_found():
    ev = _evaluator_returning(
        '{"verdicts": [{"claim": "a", "found": true}, {"claim": "b", "found": true}]}'
    )
    assert ev._context_recall("reference", ["c1", "c2"]) == 1.0


def test_ragas_scores_overall_is_mean():
    assert RAGASScores(0.8, 0.6, 0.7, 0.9).overall == 0.75
