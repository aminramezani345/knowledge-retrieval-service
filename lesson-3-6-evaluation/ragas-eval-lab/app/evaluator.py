"""RAGAS-style evaluation with Gemini as the judge.

Four metrics, each a single JSON-returning judge call:
- faithfulness:      fraction of answer claims supported by the contexts
- answer_relevancy:  how well the answer addresses the question (0-1)
- context_precision: fraction of retrieved contexts that are useful
- context_recall:    fraction of reference claims found in the contexts
"""

from dataclasses import dataclass

from app.llm_utils import generate_with_retry, get_llm, parse_json


def _extract_verdicts(data) -> list[dict]:
    """Pull a verdict list out of judge output, tolerating shape drift."""
    if isinstance(data, list):
        return [v for v in data if isinstance(v, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("verdicts"), list):
            return [v for v in data["verdicts"] if isinstance(v, dict)]
        for value in data.values():  # fall back to the first list of dicts
            if isinstance(value, list) and all(isinstance(v, dict) for v in value):
                return value
    return []


def _extract_score(data) -> float:
    if isinstance(data, (int, float)):
        return float(data)
    if isinstance(data, dict):
        if isinstance(data.get("score"), (int, float)):
            return float(data["score"])
        for value in data.values():
            if isinstance(value, (int, float)):
                return float(value)
    return 0.0


@dataclass
class RAGASScores:
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float

    @property
    def overall(self) -> float:
        mean = (
            self.faithfulness
            + self.answer_relevancy
            + self.context_precision
            + self.context_recall
        ) / 4
        return round(mean, 4)


def _format_contexts(contexts: list[str]) -> str:
    return "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))


def _fraction_true(verdicts: list[dict], key: str, empty: float) -> float:
    if not verdicts:
        return empty
    true_count = sum(1 for v in verdicts if v.get(key))
    return true_count / len(verdicts)


class RAGASEvaluator:
    """Judges RAG outputs with an LLM. Pass `model=` to inject a fake in tests."""

    def __init__(self, model=None, model_name: str = "gemini-2.5-flash"):
        self._model = model
        self.model_name = model_name

    @property
    def model(self):
        if self._model is None:
            self._model = get_llm(self.model_name)
        return self._model

    def _judge(self, prompt: str) -> dict:
        response = generate_with_retry(self.model, prompt, json_mode=True)
        return parse_json(response.text)

    def _faithfulness(self, answer: str, contexts: list[str]) -> float:
        prompt = (
            "You are evaluating FAITHFULNESS. Break the ANSWER into discrete factual "
            "claims, and for each decide whether it is supported by the CONTEXT.\n"
            'Return JSON: {"verdicts": [{"claim": "...", "supported": true|false}, ...]}\n\n'
            f"CONTEXT:\n{_format_contexts(contexts)}\n\nANSWER:\n{answer}"
        )
        return _fraction_true(_extract_verdicts(self._judge(prompt)), "supported", empty=1.0)

    def _answer_relevancy(self, question: str, answer: str) -> float:
        prompt = (
            "You are evaluating ANSWER RELEVANCY: how directly and completely the "
            "ANSWER addresses the QUESTION (ignore factual correctness).\n"
            'Return JSON: {"score": <float 0.0-1.0>}\n\n'
            f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
        )
        score = _extract_score(self._judge(prompt))
        return max(0.0, min(1.0, score))

    def _context_precision(self, question: str, contexts: list[str]) -> float:
        prompt = (
            "You are evaluating CONTEXT PRECISION. For each retrieved CONTEXT item, "
            "decide whether it is useful for answering the QUESTION.\n"
            'Return JSON: {"verdicts": [{"useful": true|false}, ...]} '
            "with one entry per context item, in order.\n\n"
            f"QUESTION:\n{question}\n\nCONTEXT:\n{_format_contexts(contexts)}"
        )
        return _fraction_true(_extract_verdicts(self._judge(prompt)), "useful", empty=0.0)

    def _context_recall(self, reference: str, contexts: list[str]) -> float:
        prompt = (
            "You are evaluating CONTEXT RECALL. Break the REFERENCE answer into claims, "
            "and for each decide whether it can be attributed to the CONTEXT.\n"
            'Return JSON: {"verdicts": [{"claim": "...", "found": true|false}, ...]}\n\n'
            f"REFERENCE:\n{reference}\n\nCONTEXT:\n{_format_contexts(contexts)}"
        )
        return _fraction_true(_extract_verdicts(self._judge(prompt)), "found", empty=0.0)

    def evaluate(
        self, question: str, answer: str, contexts: list[str], reference: str
    ) -> RAGASScores:
        return RAGASScores(
            faithfulness=self._faithfulness(answer, contexts),
            answer_relevancy=self._answer_relevancy(question, answer),
            context_precision=self._context_precision(question, contexts),
            context_recall=self._context_recall(reference, contexts),
        )
