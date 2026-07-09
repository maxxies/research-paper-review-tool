"""Semantic ranking with a local bi-encoder (all-MiniLM-L6-v2, ~80MB, CPU).

The FULL natural-language query (not the keyword-stripped variant) is
embedded against "title. abstract" for each paper -- descriptive project
queries are exactly where embeddings beat keyword APIs.

Review intent is handled as a soft boost plus optional hard filter:
semantic similarity alone can't reliably tell a survey from a regular
paper, so we use the deterministic is_review flag from the sources.
"""
from __future__ import annotations

import re

import numpy as np
from sentence_transformers import SentenceTransformer

from ..models import Paper

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None

_REVIEW_TITLE = re.compile(r"\b(survey|review|overview)\b", re.IGNORECASE)


def load_model() -> SentenceTransformer:
    """Load once at startup (avoids first-query latency spikes)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME, device="cpu")
    return _model


def rank(
    query: str,
    papers: list[Paper],
    review_intent: bool = False,
    top_k: int = 20,
) -> list[Paper]:
    if not papers:
        return []

    model = load_model()

    docs = [f"{p.title}. {p.abstract[:1200]}".strip() for p in papers]
    q_emb = model.encode([query], normalize_embeddings=True)
    d_emb = model.encode(docs, normalize_embeddings=True, batch_size=32)
    sims = (d_emb @ q_emb.T).ravel()

    for p, s in zip(papers, sims):
        score = float(s)
        is_reviewish = p.is_review or bool(_REVIEW_TITLE.search(p.title))
        if review_intent and is_reviewish:
            score += 0.15  # soft boost so surveys rise to the top
        # papers without abstracts rank on title alone; small penalty for
        # the missing evidence rather than excluding them outright
        if not p.abstract:
            score -= 0.05
        p.score = round(score, 4)
        p.is_review = is_reviewish

    ranked = sorted(papers, key=lambda p: p.score, reverse=True)

    if review_intent:
        reviews = [p for p in ranked if p.is_review]
        # hard filter only when it doesn't starve results
        if len(reviews) >= 5:
            ranked = reviews

    return ranked[:top_k]
