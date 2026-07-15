"""Crossref client -- free, no key. Set OPENALEX_MAILTO (reused) to join
the polite pool. Abstracts arrive as JATS XML fragments and are cleaned.
"""

from __future__ import annotations

import os
import re

import httpx

from ..models import Paper

_BASE = "https://api.crossref.org/works"
_MAILTO = os.environ.get("OPENALEX_MAILTO", "")
_TAGS = re.compile(r"<[^>]+>")
_REVIEW_TITLE = re.compile(r"\b(survey|review|overview)\b", re.IGNORECASE)


def _clean_abstract(raw: str | None) -> str:
    if not raw:
        return ""
    text = _TAGS.sub(" ", raw)
    return re.sub(r"\s+", " ", text).strip()


async def search(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 15,
    errors: list[str] | None = None,
) -> list[Paper]:
    params: dict = {
        "query": query,
        "rows": limit,
        "select": "title,abstract,DOI,issued,author,URL,is-referenced-by-count,type",
    }
    if _MAILTO:
        params["mailto"] = _MAILTO
    try:
        r = await client.get(_BASE, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as e:
        if errors is not None:
            errors.append(f"crossref: HTTP {e.response.status_code}")
        return []
    except (httpx.HTTPError, ValueError) as e:
        if errors is not None:
            errors.append(f"crossref: {type(e).__name__}")
        return []

    papers: list[Paper] = []
    for item in (data.get("message") or {}).get("items") or []:
        titles = item.get("title") or []
        title = titles[0] if titles else ""
        if not title:
            continue
        issued = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
        year = issued[0] if issued and isinstance(issued[0], int) else None
        authors = [
            " ".join(filter(None, [a.get("given"), a.get("family")]))
            for a in (item.get("author") or [])
        ][:8]
        papers.append(
            Paper(
                title=title,
                abstract=_clean_abstract(item.get("abstract")),
                url=item.get("URL") or "",
                year=year,
                authors=[a for a in authors if a],
                source="crossref",
                doi=item.get("DOI") or "",
                citation_count=item.get("is-referenced-by-count"),
                is_review=(
                    item.get("type") == "review-article"
                    or bool(_REVIEW_TITLE.search(title))
                ),
            )
        )
    return papers
