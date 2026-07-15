"""Europe PMC client -- free, no key. Adds biomedical / life-science
coverage (PubMed, PMC, preprints) that the CS-leaning sources miss.
"""

from __future__ import annotations

import re

import httpx

from ..models import Paper

_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_REVIEW_TITLE = re.compile(r"\b(survey|review|overview|meta-analysis)\b", re.IGNORECASE)


async def search(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 15,
    errors: list[str] | None = None,
) -> list[Paper]:
    params = {
        "query": query,
        "format": "json",
        "pageSize": limit,
        "resultType": "core",
    }
    try:
        r = await client.get(_BASE, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as e:
        if errors is not None:
            errors.append(f"europepmc: HTTP {e.response.status_code}")
        return []
    except (httpx.HTTPError, ValueError) as e:
        if errors is not None:
            errors.append(f"europepmc: {type(e).__name__}")
        return []

    papers: list[Paper] = []
    for item in ((data.get("resultList") or {}).get("result")) or []:
        title = item.get("title") or ""
        if not title:
            continue
        pub_types = (
            item.get("pubTypeList", {}).get("pubType", [])
            if isinstance(item.get("pubTypeList"), dict)
            else []
        )
        year = None
        if item.get("pubYear") and str(item["pubYear"]).isdigit():
            year = int(item["pubYear"])

        pdf_url = ""
        ftl = (item.get("fullTextUrlList") or {}).get("fullTextUrl") or []
        for u in ftl:
            if u.get("documentStyle") == "pdf" and u.get("url"):
                pdf_url = u["url"]
                break

        url = ""
        if item.get("doi"):
            url = f"https://doi.org/{item['doi']}"
        elif item.get("pmid"):
            url = f"https://europepmc.org/abstract/MED/{item['pmid']}"

        authors = [
            a.strip() for a in (item.get("authorString") or "").split(",") if a.strip()
        ][:8]

        papers.append(
            Paper(
                title=title,
                abstract=item.get("abstractText") or "",
                url=url,
                pdf_url=pdf_url,
                year=year,
                authors=authors,
                source="europepmc",
                doi=item.get("doi") or "",
                citation_count=item.get("citedByCount"),
                is_review=(
                    any("review" in str(t).lower() for t in pub_types)
                    or bool(_REVIEW_TITLE.search(title))
                ),
            )
        )
    return papers
