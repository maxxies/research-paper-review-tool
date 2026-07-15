"""Citation map -- Litmaps-style analysis over already-ranked results.

Given the ranked papers from a search (no re-search needed), builds two views
using the free OpenAlex citation graph:

  FOUNDATIONAL: works cited by several of your results. If 4 of your top
  papers all cite the same 2019 paper, that's the shared ancestor you
  should probably read first.

  FRONTIER: recent works that cite several of your results. These sit
  downstream of your reading list -- where the conversation is going.

All calls are OpenAlex (free). Papers found via arXiv/Crossref/etc. are
resolved to OpenAlex records by DOI, falling back to title search.
"""

from __future__ import annotations

import asyncio
import os
from collections import Counter, defaultdict

import httpx

_BASE = "https://api.openalex.org/works"
_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

MAX_SEED_PAPERS = 10  # top-ranked papers used as seeds
MAX_FOUNDATIONAL = 8
MAX_FRONTIER = 8
CITING_PER_SEED = 25  # citing works fetched per seed for frontier tally


def _params(extra: dict | None = None) -> dict:
    p = dict(extra or {})
    if _MAILTO:
        p["mailto"] = _MAILTO
    return p


async def _resolve(client: httpx.AsyncClient, paper: dict) -> dict | None:
    """Resolve a ranked paper (dict form) to an OpenAlex work record."""
    # Already have the ID and its reference list from search time
    if paper.get("openalex_id") and paper.get("referenced_works"):
        return {
            "id": paper["openalex_id"],
            "referenced_works": paper["referenced_works"],
            "display_name": paper.get("title", ""),
        }
    try:
        if paper.get("openalex_id"):
            r = await client.get(
                f"{_BASE}/{paper['openalex_id']}", params=_params(), timeout=12
            )
        elif paper.get("doi"):
            r = await client.get(
                f"{_BASE}/doi:{paper['doi']}", params=_params(), timeout=12
            )
        else:
            r = await client.get(
                _BASE,
                params=_params({"search": paper.get("title", "")[:200], "per-page": 1}),
                timeout=12,
            )
        r.raise_for_status()
        data = r.json()
        rec = (data.get("results") or [None])[0] if "results" in data else data
        if not rec or not rec.get("id"):
            return None
        return {
            "id": rec["id"].rsplit("/", 1)[-1],
            "referenced_works": [
                w.rsplit("/", 1)[-1] for w in (rec.get("referenced_works") or [])
            ],
            "display_name": rec.get("display_name", ""),
        }
    except (httpx.HTTPError, ValueError):
        return None


async def _fetch_work(client: httpx.AsyncClient, work_id: str) -> dict | None:
    try:
        r = await client.get(f"{_BASE}/{work_id}", params=_params(), timeout=12)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError):
        return None


async def _fetch_citing(client: httpx.AsyncClient, work_id: str) -> list[dict]:
    try:
        r = await client.get(
            _BASE,
            params=_params(
                {
                    "filter": f"cites:{work_id}",
                    "per-page": CITING_PER_SEED,
                    "sort": "cited_by_count:desc",
                }
            ),
            timeout=12,
        )
        r.raise_for_status()
        return r.json().get("results") or []
    except (httpx.HTTPError, ValueError):
        return []


def _brief(rec: dict) -> dict:
    """Trim an OpenAlex record to display fields."""
    return {
        "id": (rec.get("id") or "").rsplit("/", 1)[-1],
        "title": rec.get("display_name") or "",
        "year": rec.get("publication_year"),
        "citation_count": rec.get("cited_by_count"),
        "url": ((rec.get("primary_location") or {}).get("landing_page_url"))
        or (rec.get("doi") or "")
        or (rec.get("id") or ""),
        "authors": [
            (a.get("author") or {}).get("display_name", "")
            for a in (rec.get("authorships") or [])
        ][:3],
    }


async def build_citation_map(papers: list[dict]) -> dict:
    """papers: list of ranked-paper dicts (title, doi, openalex_id,
    referenced_works, ...). Returns {"foundational": [...], "frontier": [...],
    "resolved": int, "seed_count": int}. Each entry carries "shared_by":
    how many of the seed papers connect to it.
    """
    seeds_in = papers[:MAX_SEED_PAPERS]

    async with httpx.AsyncClient(
        headers={"User-Agent": "paper-scout/0.1 (open-source research tool)"},
        follow_redirects=True,
    ) as client:
        resolved = await asyncio.gather(*[_resolve(client, p) for p in seeds_in])
        seeds = [s for s in resolved if s]
        seed_ids = {s["id"] for s in seeds}

        # ---- FOUNDATIONAL: co-cited references ------------------------
        ref_counter: Counter[str] = Counter()
        for s in seeds:
            for ref in set(s["referenced_works"]):
                if ref not in seed_ids:  # don't surface the seeds themselves
                    ref_counter[ref] += 1
        co_cited = [
            (rid, c)
            for rid, c in ref_counter.most_common(MAX_FOUNDATIONAL * 3)
            if c >= 2
        ]
        co_cited = co_cited[:MAX_FOUNDATIONAL]
        co_cited_ids = {rid for rid, _ in co_cited}

        edges: list[dict] = []  # {source, target, kind}
        for s in seeds:
            for ref in set(s["referenced_works"]):
                if ref in co_cited_ids:
                    edges.append({"source": s["id"], "target": ref, "kind": "cites"})

        foundational_recs = await asyncio.gather(
            *[_fetch_work(client, rid) for rid, _ in co_cited]
        )
        foundational = []
        for (rid, count), rec in zip(co_cited, foundational_recs):
            if rec:
                b = _brief(rec)
                b["shared_by"] = count
                foundational.append(b)

        # ---- FRONTIER: works citing multiple seeds ---------------------
        citing_lists = await asyncio.gather(
            *[_fetch_citing(client, s["id"]) for s in seeds]
        )
        citing_count: Counter[str] = Counter()
        citing_rec: dict[str, dict] = {}
        for lst in citing_lists:
            for rec in lst:
                wid = (rec.get("id") or "").rsplit("/", 1)[-1]
                if not wid or wid in seed_ids:
                    continue
                citing_count[wid] += 1
                citing_rec[wid] = rec

        # record which seeds each citing work connects to (for graph edges)
        citing_targets: defaultdict[str, set[str]] = defaultdict(set)
        for s, lst in zip(seeds, citing_lists):
            for rec in lst:
                wid = (rec.get("id") or "").rsplit("/", 1)[-1]
                if wid and wid not in seed_ids:
                    citing_targets[wid].add(s["id"])

        # prefer works citing >=2 seeds; fill remainder with highest-cited single-seed citers
        multi = [(w, c) for w, c in citing_count.most_common() if c >= 2]
        single = [(w, c) for w, c in citing_count.items() if c == 1]
        single.sort(
            key=lambda wc: citing_rec[wc[0]].get("cited_by_count") or 0, reverse=True
        )
        chosen = (multi + single)[:MAX_FRONTIER]

        frontier = []
        for wid, count in chosen:
            b = _brief(citing_rec[wid])
            b["shared_by"] = count
            frontier.append(b)
            for sid in citing_targets[wid]:
                edges.append({"source": wid, "target": sid, "kind": "cited_by"})

        seed_briefs = [
            {
                "id": s["id"],
                "title": (nxt.get("title") or s.get("display_name") or ""),
                "url": nxt.get("url", ""),
            }
            for s, nxt in zip(seeds, seeds_in)
        ]

    return {
        "foundational": foundational,
        "frontier": frontier,
        "seeds": seed_briefs,
        "edges": edges,
        "resolved": len(seeds),
        "seed_count": len(seeds_in),
    }
