"""Semantic ranking: bi-encoder retrieval + cross-encoder reranking.

Stage 1 (bi-encoder, all-MiniLM-L6-v2, full precision): embeds the query
and every title+abstract, cosine similarity, keeps the top RERANK_POOL.

Stage 2 (cross-encoder, ms-marco-MiniLM-L-6-v2): reads each (query, doc)
pair *jointly* -- far more accurate than comparing pre-computed vectors --
and produces the final relevance score (sigmoid of the logit, 0-1).

Both models auto-use CUDA when available (ZeroGPU grants it inside the
@spaces.GPU-decorated function that calls rank()).
"""

from __future__ import annotations

import re

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from ..models import Paper

_BI_MODEL = "BAAI/bge-large-en-v1.5"
_CROSS_MODEL = "BAAI/bge-reranker-large"
RERANK_POOL = 100  # bi-encoder shortlist size fed to the cross-encoder

# bge-*-en-v1.5 models embed queries with this instruction prefix;
# documents (and symmetric phrase comparisons) are embedded bare.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_bi: SentenceTransformer | None = None
_cross: CrossEncoder | None = None

_REVIEW_TITLE = re.compile(r"\b(survey|review|overview)\b", re.IGNORECASE)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model() -> None:
    """Load both models once per worker process."""
    global _bi, _cross
    dev = _device()
    if _bi is None:
        _bi = SentenceTransformer(_BI_MODEL, device=dev)
    if _cross is None:
        _cross = CrossEncoder(_CROSS_MODEL, device=dev, max_length=512)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def encode(texts: list[str]) -> np.ndarray:
    """L2-normalized embeddings from the bi-encoder (used by HyDE phrase
    selection as well as ranking)."""
    load_model()
    assert _bi is not None
    return _bi.encode(texts, normalize_embeddings=True, batch_size=64)


def rank(
    query: str,
    papers: list[Paper],
    review_intent: bool = False,
    top_k: int = 20,
    hyde_docs: list[str] | None = None,
) -> list[Paper]:
    """hyde_docs: optional hypothetical abstracts (multi-HyDE). Their mean
    embedding is averaged with the query embedding for the bi-encoder
    shortlist -- abstract-shaped vectors match real abstracts better than
    question-shaped ones. The cross-encoder still scores against the
    ORIGINAL query, which is the input distribution it was trained on."""
    if not papers:
        return []
    load_model()
    assert _bi is not None and _cross is not None

    docs = [f"{p.title}. {p.abstract[:1200]}".strip() for p in papers]

    # ---- Stage 1: bi-encoder shortlist -------------------------------
    q_emb = _bi.encode([_QUERY_PREFIX + query], normalize_embeddings=True)
    if hyde_docs:
        h_emb = _bi.encode(hyde_docs, normalize_embeddings=True).mean(
            axis=0, keepdims=True
        )
        q_emb = q_emb + h_emb
        q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    d_emb = _bi.encode(docs, normalize_embeddings=True, batch_size=64)
    sims = (d_emb @ q_emb.T).ravel()

    order = np.argsort(-sims)[: min(RERANK_POOL, len(papers))]
    shortlist = [papers[i] for i in order]
    shortlist_docs = [docs[i] for i in order]

    # ---- Stage 2: cross-encoder rerank -------------------------------
    pairs = [(query, d) for d in shortlist_docs]
    logits = np.asarray(_cross.predict(pairs, batch_size=32))
    cross_scores = _sigmoid(logits)

    for p, s in zip(shortlist, cross_scores):
        score = float(s)
        is_reviewish = p.is_review or bool(_REVIEW_TITLE.search(p.title))
        if review_intent and is_reviewish:
            score += 0.15
        if not p.abstract:
            score -= 0.05
        p.score = round(score, 4)
        p.is_review = is_reviewish

    ranked = sorted(shortlist, key=lambda p: p.score, reverse=True)

    if review_intent:
        reviews = [p for p in ranked if p.is_review]
        if len(reviews) >= 5:
            ranked = reviews

    return ranked[:top_k]
