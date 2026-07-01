"""Embeddings from scratch — a hands-on lab.

Section 1: cosine similarity implemented with pure-Python builtins.
Section 2: real embeddings via sentence-transformers (all-MiniLM-L6-v2).
Section 3: an 8x8 similarity matrix over clinical notes.
Section 4: a tiny semantic-search loop (find_top_k).

The pure-Python cosine_similarity from Section 1 is reused in Sections 3 & 4 —
it works on plain lists *and* on the numpy vectors the model returns.
"""

import math
from functools import lru_cache

# --------------------------------------------------------------------------- #
# SECTION 1 — math from scratch (no numpy)
# --------------------------------------------------------------------------- #


def dot_product(v1, v2):
    """Sum of elementwise products."""
    return sum(a * b for a, b in zip(v1, v2))


def magnitude(v):
    """Euclidean (L2) norm."""
    return math.sqrt(sum(x * x for x in v))


def cosine_similarity(v1, v2):
    """Cosine of the angle between two vectors; 0.0 if either is a zero vector."""
    mag = magnitude(v1) * magnitude(v2)
    if mag == 0:
        return 0.0
    return dot_product(v1, v2) / mag


# --------------------------------------------------------------------------- #
# SECTION 2 — clinical corpus + real embeddings
# --------------------------------------------------------------------------- #

CLINICAL_TEXTS = [
    "Patient presents with chest pain and shortness of breath",   # 1 cardiac
    "Substernal pressure radiating to the left arm",              # 2 cardiac
    "Elevated troponin consistent with NSTEMI",                   # 3 cardiac
    "ST elevation in anterolateral leads on ECG",                 # 4 cardiac
    "Patient reports severe headache and vomiting",               # 5 neuro
    "Blood pressure 210/120, hypertensive emergency",             # 6 htn
    "Routine follow-up visit, no new complaints",                 # 7 routine
    "Patient discharged in stable condition",                     # 8 routine
]


@lru_cache(maxsize=1)
def get_model():
    """Load all-MiniLM-L6-v2 once (downloads ~90MB on first run)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    """Return a numpy array of embeddings, shape (len(texts), 384)."""
    return get_model().encode(list(texts))


# --------------------------------------------------------------------------- #
# SECTION 4 — semantic search (used by tests; defined here for import)
# --------------------------------------------------------------------------- #


def find_top_k(query, texts, embeddings, k=3):
    """Return the top-k (text, score) pairs most similar to `query`."""
    query_vec = get_model().encode([query])[0]
    scored = [
        (text, float(cosine_similarity(query_vec, emb)))
        for text, emb in zip(texts, embeddings)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


# --------------------------------------------------------------------------- #
# Demo driver
# --------------------------------------------------------------------------- #


def _section1():
    print("=" * 70)
    print("SECTION 1 — cosine similarity from scratch (3D handcrafted vectors)")
    print("=" * 70)
    chest_pain = [0.82, -0.31, 0.45]
    substernal = [0.79, -0.28, 0.43]
    ate_lunch = [-0.42, 0.61, -0.33]
    pairs = [
        ("chest_pain", "substernal", chest_pain, substernal),
        ("chest_pain", "ate_lunch", chest_pain, ate_lunch),
        ("substernal", "ate_lunch", substernal, ate_lunch),
    ]
    for n1, n2, a, b in pairs:
        print(f"  cos({n1:<11}, {n2:<11}) = {cosine_similarity(a, b):+.4f}")
    print("  -> chest_pain ~ substernal (near 1.0); both vs ate_lunch are negative.\n")


def _section2():
    print("=" * 70)
    print("SECTION 2 — real embeddings (all-MiniLM-L6-v2)")
    print("=" * 70)
    embeddings = embed(CLINICAL_TEXTS)
    print(f"  embedded {len(CLINICAL_TEXTS)} texts -> shape {embeddings.shape}")
    print(f"  each vector has {embeddings.shape[1]} dimensions\n")
    return embeddings


def _section3(embeddings):
    print("=" * 70)
    print("SECTION 3 — 8x8 cosine similarity matrix")
    print("=" * 70)
    n = len(CLINICAL_TEXTS)
    header = "      " + "".join(f"{i + 1:>7}" for i in range(n))
    print(header)
    for i in range(n):
        row = f"  [{i + 1}] " + "".join(
            f"{cosine_similarity(embeddings[i], embeddings[j]):>7.2f}" for j in range(n)
        )
        print(row)
    print("\n  Legend: [1-4] cardiac, [5] headache, [6] hypertensive, [7-8] routine")
    print("  -> cardiac notes [1-4] are mutually elevated, but shared sentence")
    print("     structure also lifts similarity (e.g. [1]-[5]): embeddings capture")
    print("     phrasing as well as meaning.\n")


def _section4(embeddings):
    print("=" * 70)
    print("SECTION 4 — semantic search (find_top_k, k=3)")
    print("=" * 70)
    queries = ["chest tightness cardiac", "neurological symptoms", "normal patient"]
    for query in queries:
        print(f"\n  query: {query!r}")
        for rank, (text, score) in enumerate(find_top_k(query, CLINICAL_TEXTS, embeddings, k=3), 1):
            print(f"    {rank}. ({score:.3f})  {text}")
    print()


def main():
    _section1()
    embeddings = _section2()
    _section3(embeddings)
    _section4(embeddings)


if __name__ == "__main__":
    main()
