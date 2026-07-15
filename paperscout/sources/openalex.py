"""OpenAlex client -- free, no key. Abstracts arrive as an inverted index
and are reconstructed here. Include a mailto param to join the polite pool
(faster, more reliable): set OPENALEX_MAILTO env var.
"""

from __future__ import annotations

import os

import httpx

from ..models import Paper

_BASE = "https://api.openalex.org/works"
_MAILTO = os.environ.get("OPENALEX_MAILTO", "")


def _rebuild_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


async def search(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 20,
    reviews_only: bool = False,
    errors: list[str] | None = None,
) -> list[Paper]:
    params: dict = {"search": query, "per-page": limit}
    if reviews_only:
        params["filter"] = "type:review"
    if _MAILTO:
        params["mailto"] = _MAILTO

    try:
        r = await client.get(_BASE, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as e:
        if errors is not None:
            errors.append(f"openalex: HTTP {e.response.status_code}")
        return []
    except (httpx.HTTPError, ValueError) as e:
        if errors is not None:
            errors.append(f"openalex: {type(e).__name__}")
        return []

    papers: list[Paper] = []
    for item in data.get("results") or []:
        oa = item.get("open_access") or {}
        loc = item.get("primary_location") or {}
        oa_id = (item.get("id") or "").rsplit("/", 1)[-1]
        refs = [w.rsplit("/", 1)[-1] for w in (item.get("referenced_works") or [])][
            :100
        ]
        papers.append(
            Paper(
                title=item.get("display_name") or "",
                openalex_id=oa_id,
                referenced_works=refs,
                abstract=_rebuild_abstract(item.get("abstract_inverted_index")),
                url=(loc.get("landing_page_url") or item.get("id") or ""),
                pdf_url=oa.get("oa_url") or "",
                year=item.get("publication_year"),
                authors=[
                    (a.get("author") or {}).get("display_name", "")
                    for a in (item.get("authorships") or [])
                ][:8],
                source="openalex",
                doi=(item.get("doi") or "").replace("https://doi.org/", ""),
                citation_count=item.get("cited_by_count"),
                is_review=item.get("type") == "review",
            )
        )
    return papers
