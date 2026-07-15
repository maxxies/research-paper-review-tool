"""Semantic Scholar client -- free Graph API, no key required.

Unauthenticated access is rate-limited (shared pool); failures degrade
gracefully to an empty list so the other sources still serve results.
"""

from __future__ import annotations

import os

import httpx

from ..models import Paper

_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
_FIELDS = "title,abstract,url,year,authors,externalIds,publicationTypes,citationCount,openAccessPdf"


async def search(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 20,
    errors: list[str] | None = None,
) -> list[Paper]:
    params = {"query": query, "limit": limit, "fields": _FIELDS}
    headers = {}
    api_key = os.environ.get("S2_API_KEY", "")
    if api_key:
        headers["x-api-key"] = api_key
    try:
        r = await client.get(_BASE, params=params, timeout=12, headers=headers)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as e:
        if errors is not None:
            errors.append(f"semantic_scholar: HTTP {e.response.status_code}")
        return []
    except (httpx.HTTPError, ValueError) as e:
        if errors is not None:
            errors.append(f"semantic_scholar: {type(e).__name__}")
        return []

    papers: list[Paper] = []
    for item in data.get("data") or []:
        pub_types = item.get("publicationTypes") or []
        ext = item.get("externalIds") or {}
        oa = item.get("openAccessPdf") or {}
        papers.append(
            Paper(
                title=item.get("title") or "",
                abstract=item.get("abstract") or "",
                url=item.get("url") or "",
                pdf_url=oa.get("url") or "",
                year=item.get("year"),
                authors=[a.get("name", "") for a in (item.get("authors") or [])][:8],
                source="semantic_scholar",
                doi=ext.get("DOI") or "",
                citation_count=item.get("citationCount"),
                is_review="Review" in pub_types,
            )
        )
    return papers
