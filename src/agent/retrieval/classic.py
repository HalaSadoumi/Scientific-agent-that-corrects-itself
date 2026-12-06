"""Local lexical retrieval baselines for evaluation without an API model."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in re.findall(r"[\w]+", text)]


def tfidf_search(query: str, chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Rank a corpus with smoothed TF-IDF and cosine similarity."""
    if not chunks:
        return []
    tokenized = [_tokens(chunk["text"]) for chunk in chunks]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    total_documents = len(chunks)
    idf = {
        token: math.log((total_documents + 1) / (frequency + 1)) + 1
        for token, frequency in document_frequency.items()
    }

    def weighted(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {
            token: (1 + math.log(count)) * idf[token]
            for token, count in counts.items()
            if token in idf
        }

    query_vector = weighted(_tokens(query))
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    if not query_norm:
        return []

    ranked: list[dict[str, Any]] = []
    for chunk, tokens in zip(chunks, tokenized, strict=True):
        document_vector = weighted(tokens)
        document_norm = math.sqrt(sum(value * value for value in document_vector.values()))
        if not document_norm:
            continue
        dot = sum(value * document_vector.get(token, 0.0) for token, value in query_vector.items())
        if dot <= 0:
            continue
        hit = dict(chunk)
        hit["score"] = dot / (query_norm * document_norm)
        ranked.append(hit)
    ranked.sort(key=lambda hit: hit["score"], reverse=True)
    return ranked[:limit]
