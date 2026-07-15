from __future__ import annotations

import asyncio
import html

import gradio as gr
import httpx
import spaces

from paperscout.pipeline import query as qp
from paperscout.pipeline.citations import build_citation_map
from paperscout.pipeline.dedupe import dedupe
from paperscout.pipeline.graph import render_graph_svg
from paperscout.pipeline.hyde import hypothetical_abstracts, salient_phrases, sub_queries
from paperscout.pipeline.ranker import encode, load_model, rank
from paperscout.sources import arxiv, crossref, europepmc, openalex, semantic_scholar

PER_SOURCE_LIMIT = 40
TOP_K = 30


# --------------------------------------------------------------------------
# GPU-decorated search core (sync wrapper; ZeroGPU requires a plain def)
# --------------------------------------------------------------------------
@spaces.GPU(duration=120)
def run_search_gpu(q: str) -> tuple[str, str, list[dict]]:
    """Returns (meta_html, results_html, ranked_papers_as_dicts)."""
    load_model()

    # ---- Query understanding (all local, all degrade gracefully) ------
    variants = qp.expand(q)
    hyde_docs = hypothetical_abstracts(q, n=2)              # multi-HyDE
    hyde_variants = salient_phrases(q, hyde_docs, encode, top_n=2, existing=variants)
    subqs = [s for s in sub_queries(q, n=3) if s not in variants and s not in hyde_variants]

    return asyncio.run(_search_async(q, variants, hyde_variants, subqs, hyde_docs))


async def _search_async(
    q: str,
    variants: list[str],
    hyde_variants: list[str],
    subqs: list[str],
    hyde_docs: list[str],
) -> tuple[str, str, list[dict]]:
    review_intent = qp.detect_review_intent(q)
    all_variants = variants + hyde_variants + subqs

    errors: list[str] = []

    async def wave(client, queries: list[str], include_slow: bool) -> list:
        tasks = []
        for i, v in enumerate(queries):
            tasks.append(arxiv.search(client, v, PER_SOURCE_LIMIT, errors=errors))
            tasks.append(openalex.search(client, v, PER_SOURCE_LIMIT, errors=errors))
            if include_slow and i == 0:  # keyless/rate-limited APIs: one variant
                tasks.append(semantic_scholar.search(client, v, PER_SOURCE_LIMIT, errors=errors))
                tasks.append(crossref.search(client, v, PER_SOURCE_LIMIT, errors=errors))
                tasks.append(europepmc.search(client, v, PER_SOURCE_LIMIT, errors=errors))
        nested = await asyncio.gather(*tasks, return_exceptions=True)
        out = []
        for r in nested:
            if isinstance(r, list):
                out.extend(r)
        return out

    async with httpx.AsyncClient(
        headers={"User-Agent": "paper-scout/0.1 (open-source research tool)"},
        follow_redirects=True,
    ) as client:
        # ---- Wave 1: user/HyDE/sub-query variants ----------------------
        papers = await wave(client, all_variants, include_slow=True)
        if review_intent:
            papers.extend(await openalex.search(
                client, variants[0], PER_SOURCE_LIMIT, reviews_only=True, errors=errors))
        papers = dedupe(papers)

        # ---- Pseudo-relevance feedback: the corpus teaches vocabulary --
        # Rank wave 1, mine the top abstracts for distinctive phrases the
        # user (and HyDE) didn't produce, retrieve once more with them.
        prf_variants: list[str] = []
        ranked1 = await asyncio.to_thread(rank, q, papers, review_intent, 10, hyde_docs)
        prf_text = " ".join(p.abstract for p in ranked1 if p.abstract)[:6000]
        if prf_text:
            prf_variants = salient_phrases(
                q, prf_text, encode, top_n=2,
                existing=all_variants,
            )
        if prf_variants:
            papers.extend(await wave(client, prf_variants, include_slow=False))
            papers = dedupe(papers)

    total = len(papers)
    src_counts: dict[str, int] = {}
    for p in papers:
        src_counts[p.source] = src_counts.get(p.source, 0) + 1

    ranked = await asyncio.to_thread(rank, q, papers, review_intent, TOP_K, hyde_docs)

    srcs = " ".join(f"{k}:{v}" for k, v in sorted(src_counts.items()))
    variant_note = " | ".join(variants)
    if hyde_variants:
        variant_note += " | " + " | ".join(f"{v}*" for v in hyde_variants)
    if subqs:
        variant_note += " | " + " | ".join(f"{v}&#8224;" for v in subqs)
    if prf_variants:
        variant_note += " | " + " | ".join(f"{v}&#8225;" for v in prf_variants)
    err_note = ""
    if errors:
        uniq = sorted(set(errors))
        err_note = f"<div class='ps-meta ps-err'>source issues: {html.escape('; '.join(uniq))}</div>"
    meta = (
        f"<div class='ps-meta'>retrieved {total} ({html.escape(srcs)})"
        f" &middot; showing {len(ranked)}"
        f" &middot; variants: {html.escape(variant_note).replace('&amp;#8224;', '&#8224;').replace('&amp;#8225;', '&#8225;')}"
        + ("<span class='ps-pill'>hyde</span>" if hyde_docs else "")
        + ("<span class='ps-pill'>review mode</span>" if review_intent else "")
        + "</div>" + err_note
    )

    if not ranked:
        return meta, _notice(
            "No papers matched. Try fewer constraints or different phrasing — "
            "name the method or task rather than the project."
        ), []

    return meta, _render_cards(ranked), [p.model_dump() for p in ranked]


# --------------------------------------------------------------------------
# Gradio handlers (plain functions; manage state around the GPU core)
# --------------------------------------------------------------------------
def on_search(q: str, history: list[str]):
    q = (q or "").strip()
    if len(q) < 3:
        return (
            "",
            _notice("Type at least a few words describing what you need."),
            [],
            history,
            gr.update(choices=history),
            gr.update(visible=False),
            "",
        )

    meta, results, ranked = run_search_gpu(q)

    new_history = ([q] + [h for h in history if h != q])[:15]
    return (
        meta,
        results,
        ranked,
        new_history,
        gr.update(choices=new_history, value=None),
        gr.update(visible=bool(ranked)),   # show the citation-map button
        "",                                 # clear any previous map
    )


def on_citation_map(ranked: list[dict]):
    if not ranked:
        return _notice("Run a search first — the map is built from your ranked results.")
    result = asyncio.run(build_citation_map(ranked))
    return _render_citation_map(result)


def on_history_pick(choice: str):
    return choice or ""


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def _notice(text: str) -> str:
    return f"<div class='ps-empty'>{html.escape(text)}</div>"


def _safe_url(u: str) -> str:
    u = (u or "").strip()
    if u.lower().startswith(("http://", "https://")):
        return html.escape(u)
    return "#"


def _render_cards(papers) -> str:
    lo = min(p.score for p in papers)
    hi = max(p.score for p in papers)

    def rel(s: float) -> float:
        n = 1.0 if hi == lo else (s - lo) / (hi - lo)
        return 0.25 + 0.75 * n

    cards = []
    for p in papers:
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        byline = html.escape(authors)
        if p.year:
            byline += f" &middot; {p.year}"
        if p.citation_count is not None:
            byline += f" &middot; {p.citation_count} citations"

        link = _safe_url(p.url or p.pdf_url)
        badge = "<span class='ps-badge'>review</span>" if p.is_review else ""
        doi = f"<span>doi:{html.escape(p.doi)}</span>" if p.doi else ""
        abstract = (
            f"<details class='ps-abs'><summary>{html.escape(p.abstract[:280])}&hellip;</summary>"
            f"<p>{html.escape(p.abstract)}</p></details>"
            if len(p.abstract) > 280
            else (f"<p class='ps-abs-short'>{html.escape(p.abstract)}</p>" if p.abstract else "")
        )
        pdf = (
            f"<a class='ps-pdf' href='{_safe_url(p.pdf_url)}' target='_blank' rel='noopener'>pdf &#8599;</a>"
            if p.pdf_url
            else ""
        )

        cards.append(f"""
        <article class="ps-card" style="--rel:{rel(p.score):.2f}">
          <div class="ps-topline">
            <div class="ps-srcs"><span>[{html.escape(p.source)}]</span>{doi}</div>
            <div class="ps-rel"><span>rel {p.score:.3f}</span><span class="ps-gauge"><i></i></span></div>
          </div>
          <h2><a href="{link}" target="_blank" rel="noopener">{html.escape(p.title)}</a>{badge}</h2>
          <div class="ps-byline">{byline}</div>
          {abstract}
          {pdf}
        </article>""")

    return "<div class='ps-results'>" + "".join(cards) + "</div>"


def _render_map_entry(e: dict, seed_word: str) -> str:
    authors = ", ".join(a for a in e.get("authors", []) if a)
    byline = html.escape(authors)
    if e.get("year"):
        byline += f" &middot; {e['year']}"
    if e.get("citation_count") is not None:
        byline += f" &middot; {e['citation_count']} citations"
    n = e.get("shared_by", 1)
    tie = f"<span class='ps-tie'>{seed_word} {n} of your results</span>" if n >= 2 else ""
    return f"""
    <article class="ps-card ps-map-card">
      <h3><a href="{_safe_url(e.get('url', ''))}" target="_blank" rel="noopener">{html.escape(e.get('title', ''))}</a></h3>
      <div class="ps-byline">{byline} {tie}</div>
    </article>"""


def _render_citation_map(result: dict) -> str:
    foundational = result.get("foundational") or []
    frontier = result.get("frontier") or []
    resolved = result.get("resolved", 0)
    seed_count = result.get("seed_count", 0)

    parts = [
        f"<div class='ps-meta'>citation map built from {resolved}/{seed_count} "
        f"top results resolved in the OpenAlex graph</div>"
    ]

    svg = render_graph_svg(result)
    if svg:
        parts.append(f"<div class='ps-graph'>{svg}</div>")

    parts.append("<h2 class='ps-section'>Foundational — cited by several of your results</h2>")
    if foundational:
        parts.append("<div class='ps-results'>")
        parts.extend(_render_map_entry(e, "cited by") for e in foundational)
        parts.append("</div>")
    else:
        parts.append(_notice(
            "No strongly co-cited ancestors found — your results may span "
            "disconnected subfields, or reference lists weren't available."
        ))

    parts.append("<h2 class='ps-section'>Frontier — recent work citing your results</h2>")
    if frontier:
        parts.append("<div class='ps-results'>")
        parts.extend(_render_map_entry(e, "cites") for e in frontier)
        parts.append("</div>")
    else:
        parts.append(_notice("No citing works found — the results may be very new."))

    return "".join(parts)


# --------------------------------------------------------------------------
# UI -- colors via Gradio theme variables so dark mode works
# --------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 800px !important; margin: 0 auto !important; }
#ps-title h1 { font-size: 1.9rem; letter-spacing: -0.02em; margin-bottom: 0; }
#ps-title h1 .dot { color: #3b63f6; }
#ps-tag { color: var(--body-text-color-subdued); font-size: 0.92rem; margin: 2px 0 4px; }

.ps-meta { font-family: var(--font-mono, ui-monospace, monospace); font-size: 0.78rem;
  color: var(--body-text-color-subdued); margin: 6px 0; }
.ps-pill { color: #92500a; background: #fdf0d7; padding: 1px 8px; border-radius: 999px; margin-left: 6px; }

.ps-results { display: flex; flex-direction: column; gap: 12px; }
.ps-card { background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
  border-radius: 10px; padding: 16px 18px 14px; position: relative; overflow: hidden; }
.ps-card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: #3b63f6; opacity: var(--rel, 0.5); }
.ps-map-card::before { background: var(--body-text-color-subdued); opacity: 0.35; }

.ps-topline { display: flex; justify-content: space-between; gap: 12px;
  font-family: var(--font-mono, ui-monospace, monospace); font-size: 0.74rem;
  color: var(--body-text-color-subdued); margin-bottom: 6px; }
.ps-srcs span { margin-right: 8px; }
.ps-rel { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.ps-gauge { width: 64px; height: 4px; background: var(--border-color-primary);
  border-radius: 2px; overflow: hidden; display: inline-block; }
.ps-gauge i { display: block; height: 100%; background: #3b63f6; width: calc(var(--rel, 0) * 100%); }

.ps-card h2 { font-size: 1.02rem; font-weight: 600; line-height: 1.4; margin: 0; }
.ps-card h3 { font-size: 0.95rem; font-weight: 600; line-height: 1.4; margin: 0; }
.ps-card h2 a, .ps-card h3 a { color: var(--body-text-color); text-decoration: none; }
.ps-card h2 a:hover, .ps-card h3 a:hover { color: #3b63f6; text-decoration: underline; }

.ps-badge { font-family: var(--font-mono, ui-monospace, monospace); font-size: 0.7rem;
  color: #92500a; background: #fdf0d7; border-radius: 4px; padding: 1px 7px; margin-left: 8px; }
.ps-tie { font-family: var(--font-mono, ui-monospace, monospace); font-size: 0.72rem;
  color: #3b63f6; margin-left: 6px; }
.ps-byline { margin-top: 4px; font-size: 0.82rem; color: var(--body-text-color-subdued); }

.ps-abs summary, .ps-abs-short { margin-top: 8px; font-size: 0.88rem;
  color: var(--body-text-color); opacity: 0.85; cursor: pointer; }
.ps-abs p { font-size: 0.88rem; color: var(--body-text-color); opacity: 0.85; }
.ps-pdf { font-family: var(--font-mono, ui-monospace, monospace); font-size: 0.76rem; color: #3b63f6; }

.ps-section { font-size: 1.05rem; font-weight: 600; margin: 22px 0 10px;
  padding-bottom: 6px; border-bottom: 1px solid var(--border-color-primary); }
.ps-err { color: #b45309; }
.ps-graph { border: 1px solid var(--border-color-primary); border-radius: 10px;
  padding: 8px; margin: 10px 0 18px; background: var(--background-fill-secondary); }
.ps-empty { padding: 24px; border: 1px dashed var(--border-color-primary); border-radius: 10px;
  color: var(--body-text-color-subdued); font-size: 0.9rem; text-align: center; }
"""

EXAMPLES = [
    "review papers on llms",
    "papers on audio llms",
    "adversarial perturbations on images",
    "text to speech for low resource languages",
]

theme = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
)

with gr.Blocks(css=CSS, title="Paper Scout", theme=theme) as demo:
    gr.HTML("<div id='ps-title'><h1>Paper Scout<span class='dot'>.</span></h1></div>"
            "<div id='ps-tag'>Describe what you're working on — get the papers you should read, "
            "ranked semantically. Sources: arXiv &middot; Semantic Scholar &middot; OpenAlex "
            "&middot; Crossref &middot; Europe PMC.</div>")

    papers_state = gr.State([])     # ranked results of the last search
    history_state = gr.State([])    # past queries this session

    with gr.Row():
        query_box = gr.Textbox(
            show_label=False,
            placeholder="e.g. review papers on large audio language models, or: I'm testing how "
                        "small perturbations to spectrograms affect ASR robustness",
            lines=2,
            scale=5,
        )
        search_btn = gr.Button("Search", variant="primary", scale=1)

    gr.Examples(examples=EXAMPLES, inputs=query_box, label="Try:")

    with gr.Accordion("History (this session)", open=False):
        history_dd = gr.Dropdown(choices=[], label="Past searches", interactive=True)

    meta_out = gr.HTML()
    results_out = gr.HTML()

    map_btn = gr.Button("Build citation map from these results", visible=False)
    map_out = gr.HTML()

    outputs = [meta_out, results_out, papers_state, history_state, history_dd, map_btn, map_out]
    search_btn.click(on_search, inputs=[query_box, history_state], outputs=outputs)
    query_box.submit(on_search, inputs=[query_box, history_state], outputs=outputs)

    map_btn.click(on_citation_map, inputs=papers_state, outputs=map_out)
    history_dd.change(on_history_pick, inputs=history_dd, outputs=query_box)

if __name__ == "__main__":
    demo.launch()