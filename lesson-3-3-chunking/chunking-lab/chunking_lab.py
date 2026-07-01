"""Chunking strategies for RAG — a hands-on lab.

Section 1: load + clean text.
Section 2: fixed vs overlap vs sentence chunking, compared.
Section 3: Chunk objects with full metadata (overlap strategy).
Section 4: embed the chunks and run semantic search.
"""

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE_FILE = Path(__file__).parent / "sample_docs" / "clinical_guidelines.txt"


# --------------------------------------------------------------------------- #
# SECTION 1 — load + clean
# --------------------------------------------------------------------------- #


def clean_text(text: str) -> str:
    """Normalise raw document text.

    1. Re-join words split by a hyphen at a line break ("anti-\\ncoagulation").
    2. Collapse every run of whitespace (incl. newlines) into a single space.
    """
    text = re.sub(r"-\n\s*", "", text)   # must run BEFORE whitespace collapse
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_document(path: Path = SOURCE_FILE) -> str:
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# SECTION 2 — three chunking strategies
# --------------------------------------------------------------------------- #


def chunk_fixed(text: str, chunk_size: int = 200) -> list[str]:
    """Non-overlapping fixed-size character windows."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _overlap_windows(text: str, chunk_size: int, overlap: int):
    """Yield (start, end, chunk) windows with a sliding overlap."""
    step = max(chunk_size - overlap, 1)
    windows = []
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if not chunk:
            break
        windows.append((start, start + len(chunk), chunk))
        if start + chunk_size >= len(text):  # last window reached the end
            break
    return windows


def chunk_overlap(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """Fixed-size windows that overlap by `overlap` characters."""
    return [w[2] for w in _overlap_windows(text, chunk_size, overlap)]


def _split_sentences(text: str) -> list[str]:
    """Split into sentences, keeping terminal punctuation (. ! ?)."""
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]", text) if s.strip()]


def chunk_sentence(
    text: str, max_chunk_chars: int = 400, overlap_sentences: int = 1
) -> list[str]:
    """Pack whole sentences into chunks <= max_chunk_chars, overlapping by N sentences.

    Chunks never cut a sentence in half, so each one ends with . ! or ?.
    """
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
        i = max(j - overlap_sentences, i + 1)  # step back N sentences, but always advance
    return chunks


# --------------------------------------------------------------------------- #
# SECTION 3 — Chunk objects + metadata
# --------------------------------------------------------------------------- #


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    page_number: int
    chunk_index: int
    total_chunks: int
    char_start: int
    char_end: int
    created_at: str
    text: str

    def to_metadata(self) -> dict:
        """All fields except the (potentially long) text body."""
        meta = asdict(self)
        meta["text_preview"] = self.text[:60] + ("…" if len(self.text) > 60 else "")
        meta.pop("text")
        return meta


def build_chunks(
    text: str, source_file: str, chunk_size: int = 200, overlap: int = 40
) -> list[Chunk]:
    """Build Chunk objects (overlap strategy) with full metadata."""
    windows = _overlap_windows(text, chunk_size, overlap)
    total = len(windows)
    stem = Path(source_file).stem
    created_at = datetime.now(timezone.utc).isoformat()
    return [
        Chunk(
            chunk_id=f"{stem}-{idx:04d}",
            source_file=source_file,
            page_number=1,
            chunk_index=idx,
            total_chunks=total,
            char_start=start,
            char_end=end,
            created_at=created_at,
            text=chunk,
        )
        for idx, (start, end, chunk) in enumerate(windows)
    ]


# --------------------------------------------------------------------------- #
# SECTION 4 — embedding + semantic search
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts) -> np.ndarray:
    return get_model().encode(list(texts))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def semantic_search(query: str, chunks: list[Chunk], embeddings: np.ndarray, k: int = 2):
    """Return the top-k (chunk, score) pairs most similar to the query."""
    q = get_model().encode([query])[0]
    scored = [(chunk, _cosine(q, emb)) for chunk, emb in zip(chunks, embeddings)]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


# --------------------------------------------------------------------------- #
# Demo driver
# --------------------------------------------------------------------------- #


def _preview(text: str, n: int = 80) -> str:
    return (text[:n] + "…") if len(text) > n else text


def _section1() -> str:
    print("=" * 72)
    print("SECTION 1 — load and clean")
    print("=" * 72)
    raw = load_document()
    cleaned = clean_text(raw)
    print(f"  original length : {len(raw)} chars")
    print(f"  cleaned  length : {len(cleaned)} chars")
    print(f"  first 200 chars : {cleaned[:200]}\n")
    return cleaned


def _section2(text: str) -> None:
    print("=" * 72)
    print("SECTION 2 — three strategies compared")
    print("=" * 72)
    strategies = {
        "fixed   (size=200, overlap=0) ": chunk_fixed(text, chunk_size=200),
        "overlap (size=200, overlap=40)": chunk_overlap(text, chunk_size=200, overlap=40),
        "sentence(max=400, overlap=1s) ": chunk_sentence(text, max_chunk_chars=400, overlap_sentences=1),
    }
    for name, chunks in strategies.items():
        avg = sum(len(c) for c in chunks) / len(chunks)
        print(f"\n  [{name}]  chunks={len(chunks)}  avg_len={avg:.0f}")
        print(f"    first chunk: {_preview(chunks[0])}")
        print(f"    last  chunk: {_preview(chunks[-1])}")
        print(f"    boundary chunk[0] end : ...{chunks[0][-50:]!r}")
        print(f"    boundary chunk[1] start: {chunks[1][:50]!r}...")
    print(
        "\n  -> fixed: chunk[1] starts exactly where chunk[0] ended (no shared text)."
        "\n     overlap: chunk[1] starts ~40 chars BACK inside chunk[0] (shared text)."
        "\n     sentence: boundaries fall on '.', never mid-word.\n"
    )


def _section3(text: str) -> list[Chunk]:
    print("=" * 72)
    print("SECTION 3 — Chunk metadata (overlap strategy)")
    print("=" * 72)
    chunks = build_chunks(text, source_file=SOURCE_FILE.name, chunk_size=200, overlap=40)
    mid = len(chunks) // 2
    for label, idx in [("[0]", 0), (f"[middle={mid}]", mid), ("[-1]", len(chunks) - 1)]:
        print(f"\n  {label}:")
        for key, value in chunks[idx].to_metadata().items():
            print(f"    {key:<14}: {value}")
    print()
    return chunks


def _section4(chunks: list[Chunk]) -> None:
    print("=" * 72)
    print("SECTION 4 — embedding + semantic search (top 2 per query)")
    print("=" * 72)
    embeddings = embed([c.text for c in chunks])
    print(f"  embedded {len(chunks)} overlap chunks -> shape {embeddings.shape}")
    queries = [
        "What medications reduce mortality in heart failure?",
        "When should ICD be implanted?",
        "How often should patients be monitored?",
    ]
    for query in queries:
        print(f"\n  query: {query!r}")
        for rank, (chunk, score) in enumerate(semantic_search(query, chunks, embeddings, k=2), 1):
            print(f"    {rank}. ({score:.3f}) [{chunk.chunk_id} chars {chunk.char_start}-{chunk.char_end}]")
            print(f"        {_preview(chunk.text, 110)}")
    print()


def main() -> None:
    cleaned = _section1()
    _section2(cleaned)
    chunks = _section3(cleaned)
    _section4(chunks)


if __name__ == "__main__":
    main()
