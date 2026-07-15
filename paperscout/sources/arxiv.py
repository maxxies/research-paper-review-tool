"""arXiv client -- free Atom API, no key required."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import httpx

from ..models import Paper

_BASE = "https://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom"}
_REVIEW_TITLE = re.compile(r"\b(survey|review|overview)\b", re.IGNORECASE)


async def search(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 20,
    errors: list[str] | None = None,
) -> list[Paper]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
    }
    try:
        r = await client.get(_BASE, params=params, timeout=12)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        if errors is not None:
            errors.append(f"arxiv: HTTP {e.response.status_code}")
        return []
    except httpx.HTTPError as e:
        if errors is not None:
            errors.append(f"arxiv: {type(e).__name__}")
        return []

    try:
        root = ET.fromstring(r.text)
    except ET.ParseError:
        if errors is not None:
            errors.append("arxiv: ParseError")
        return []

    papers: list[Paper] = []
    for entry in root.findall("atom:entry", _NS):
        title = _text(entry, "atom:title")
        abstract = _text(entry, "atom:summary")
        url = _text(entry, "atom:id")
        published = _text(entry, "atom:published")
        year = (
            int(published[:4])
            if len(published) >= 4 and published[:4].isdigit()
            else None
        )
        authors = [_text(a, "atom:name") for a in entry.findall("atom:author", _NS)][:8]

        pdf_url = ""
        doi = ""
        for link in entry.findall("atom:link", _NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
            if link.get("title") == "doi":
                doi = link.get("href", "").replace("https://doi.org/", "")

        papers.append(
            Paper(
                title=title,
                abstract=abstract,
                url=url,
                pdf_url=pdf_url,
                year=year,
                authors=authors,
                source="arxiv",
                doi=doi,
                is_review=bool(_REVIEW_TITLE.search(title)),
            )
        )
    return papers


def _text(node: ET.Element, path: str) -> str:
    el = node.find(path, _NS)
    return re.sub(r"\s+", " ", el.text).strip() if el is not None and el.text else ""
