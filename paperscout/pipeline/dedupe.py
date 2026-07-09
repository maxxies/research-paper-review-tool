"""Cross-source deduplication.

Papers frequently appear in all three sources. Prefer the copy with the
richest metadata (longest abstract wins; keep citation counts if present).
"""
from __future__ import annotations

import re

from ..models import Paper


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def dedupe(papers: list[Paper]) -> list[Paper]:
    by_key: dict[str, Paper] = {}
    for p in papers:
        if not p.title:
            continue
        key = p.doi.lower() if p.doi else _norm_title(p.title)
        if not key:
            continue
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = p
            continue
        # merge: keep the richer record
        keep = p if len(p.abstract) > len(existing.abstract) else existing
        other = existing if keep is p else p
        keep.citation_count = keep.citation_count or other.citation_count
        keep.pdf_url = keep.pdf_url or other.pdf_url
        keep.doi = keep.doi or other.doi
        keep.year = keep.year or other.year
        keep.is_review = keep.is_review or other.is_review
        by_key[key] = keep
    return list(by_key.values())
