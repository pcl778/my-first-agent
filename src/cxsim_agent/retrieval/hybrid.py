"""Local BM25 and rank fusion for the small, prefiltered CXSim corpus."""

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from math import log1p
from unicodedata import normalize

# Keep codes intact. Overlapping Chinese bigrams preserve names without a domain dictionary.
_WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*|[\u3400-\u9fff]+")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORD.findall(normalize("NFKC", text).lower()):
        if word.isascii() or len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def lexical_coverage(query: str, documents: Mapping[str, Counter[str]]) -> float:
    q_terms = set(tokenize(query))
    if not q_terms or not documents:
        return 0.0
    coverage = max(
        sum(term in tf for term in q_terms) / len(q_terms)
        for tf in documents.values()
    )
    return max(0.0, min(1.0, coverage))

def bm25_scores(
    query: str,
    documents: Mapping[str, Counter[str]],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, float]:
    """Use only eligible chunks for document frequency and length statistics."""
    terms = sorted(set(tokenize(query)))
    n = len(documents)
    if not n or not terms:
        return {}
    avg_length = sum(tf.total() for tf in documents.values()) / n
    if not avg_length:
        return {}
    idf = {}
    for term in terms:
        df = sum(term in tf for tf in documents.values())
        if df:
            idf[term] = log1p((n - df + 0.5) / (df + 0.5))
    scores = {}
    for key, tf in documents.items():
        norm = k1 * (1 - b + b * tf.total() / avg_length)
        score = sum(
            weight * tf[term] * (k1 + 1) / (tf[term] + norm)
            for term, weight in idf.items()
            if term in tf
        )
        if score > 0:
            scores[key] = score
    return scores


def reciprocal_rank_fusion(
    dense: Sequence[str], lexical: Iterable[str]
) -> list[tuple[str, float]]:
    """The dense ranking spans the eligible set. Only lexical matches get a second vote."""
    scores = {key: 1 / (RRF_K + rank) for rank, key in enumerate(dense, 1)}
    for rank, key in enumerate(lexical, 1):
        if key in scores:
            scores[key] += 1 / (RRF_K + rank)
    # Stable sorting retains dense order for ties.
    return sorted(scores.items(), key=lambda pair: -pair[1])


def hybrid_rank(
    query: str, dense: Sequence[str], index: Mapping[str, Counter[str]]
) -> list[tuple[str, float]]:
    scores = bm25_scores(query, {key: index[key] for key in dense})
    lexical = sorted(scores, key=lambda key: (-scores[key], key))
    return reciprocal_rank_fusion(dense, lexical)
