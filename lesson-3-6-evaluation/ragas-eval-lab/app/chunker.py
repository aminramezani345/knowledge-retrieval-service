"""Text loading, cleaning, and chunking (fixed-overlap + sentence), from lesson 3.4."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def clean_text(text: str) -> str:
    """Re-join hyphenated line breaks, then collapse all whitespace to single spaces."""
    text = re.sub(r"-\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_text_file(path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _overlap_windows(text: str, chunk_size: int, overlap: int):
    step = max(chunk_size - overlap, 1)
    windows = []
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if not chunk:
            break
        windows.append((start, start + len(chunk), chunk))
        if start + chunk_size >= len(text):
            break
    return windows


def chunk_fixed_overlap(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    return [w[2] for w in _overlap_windows(text, chunk_size, overlap)]


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]", text) if s.strip()]


def chunk_by_sentences(
    text: str, max_chunk_chars: int = 300, overlap_sentences: int = 1
) -> list[str]:
    """Pack whole sentences into chunks <= max_chunk_chars (1-sentence overlap)."""
    sentences = _split_sentences(text)
    chunks: list[str] = []
    i, n = 0, len(sentences)
    while i < n:
        current: list[str] = []
        length = 0
        j = i
        while j < n:
            s = sentences[j]
            extra = len(s) + (1 if current else 0)
            if current and length + extra > max_chunk_chars:
                break
            current.append(s)
            length += extra
            j += 1
        chunks.append(" ".join(current))
        if j >= n:
            break
        i = max(j - overlap_sentences, i + 1)
    return chunks


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    page_number: int = 1
    total_chunks: int = 0
    char_start: int = 0
    char_end: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def process_document(
    path,
    source_name: str,
    strategy: str = "fixed",
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """Load -> clean -> chunk a document into Chunk objects with metadata."""
    cleaned = clean_text(load_text_file(path))

    if strategy == "sentence":
        texts = chunk_by_sentences(cleaned, max_chunk_chars=chunk_size, overlap_sentences=1)
        windows = []
        for chunk in texts:
            start = cleaned.find(chunk)
            start = start if start >= 0 else 0
            windows.append((start, start + len(chunk), chunk))
    elif strategy == "fixed":
        windows = _overlap_windows(cleaned, chunk_size, overlap)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    total = len(windows)
    return [
        Chunk(
            chunk_id=f"{source_name}-{idx:04d}",
            source_file=source_name,
            chunk_index=idx,
            text=chunk,
            page_number=1,
            total_chunks=total,
            char_start=start,
            char_end=end,
        )
        for idx, (start, end, chunk) in enumerate(windows)
    ]
