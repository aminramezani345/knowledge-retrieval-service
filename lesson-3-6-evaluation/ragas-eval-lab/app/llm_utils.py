"""Gemini client helpers: lazy loader + retry/backoff (free tier rate-limits)."""

import json
import logging
import os
import re
import time
from functools import lru_cache
from types import SimpleNamespace

import google.generativeai as genai
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"


@lru_cache(maxsize=2)
def get_gemini(model_name: str = DEFAULT_MODEL):
    """Configure Gemini once and return a cached GenerativeModel."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


class OllamaModel:
    """Local Ollama adapter exposing the same .generate_content() shape as Gemini.

    Free and unlimited (no daily quota), at the cost of lower judge quality than
    a frontier model.
    """

    def __init__(self, model_name: str = "llama3.2"):
        import ollama

        self.model_name = model_name
        self._client = ollama.Client()

    def generate_content(self, prompt, generation_config=None):
        kwargs = {}
        if generation_config and generation_config.get("response_mime_type") == "application/json":
            kwargs["format"] = "json"  # constrain Ollama output to valid JSON
        resp = self._client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return SimpleNamespace(text=resp["message"]["content"])


@lru_cache(maxsize=2)
def _get_ollama(model_name: str):
    return OllamaModel(model_name)


def get_llm(model_name: str | None = None):
    """Return the judge/generation model for the configured backend.

    LLM_BACKEND=ollama -> local llama3.2 (free); otherwise Gemini.
    """
    load_dotenv()
    backend = os.getenv("LLM_BACKEND", "gemini").lower()
    if backend == "ollama":
        return _get_ollama(os.getenv("OLLAMA_MODEL", "llama3.2"))
    return get_gemini(model_name or DEFAULT_MODEL)


def generate_with_retry(model, prompt, json_mode=False, max_attempts=6, base_delay=4.0):
    """Call model.generate_content with exponential backoff on transient errors."""
    gen_config = {"response_mime_type": "application/json"} if json_mode else None
    delay = base_delay
    last_exc = None
    for attempt in range(max_attempts):
        try:
            if gen_config is not None:
                return model.generate_content(prompt, generation_config=gen_config)
            return model.generate_content(prompt)
        except Exception as exc:  # rate limits, transient 5xx, etc.
            last_exc = exc
            if attempt < max_attempts - 1:
                logger.warning("Gemini call failed (%s); retrying in %.0fs", type(exc).__name__, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
    raise last_exc


def strip_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence if present."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
    return text.strip()


def parse_json(text: str) -> dict:
    """Parse possibly-fenced JSON; return {} on failure."""
    try:
        return json.loads(strip_fences(text))
    except (json.JSONDecodeError, TypeError):
        return {}
