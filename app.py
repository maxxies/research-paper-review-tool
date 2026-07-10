from __future__ import annotations

import asyncio
import html

import gradio as gr
import httpx
import spaces

from paperscout.pipeline import query as qp
from paperscout.pipeline.dedupe import dedupe
from paperscout.pipeline.ranker import load_model, rank
from paperscout.sources import arxiv, openalex, semantic_scholar

PER_SOURCE_LIMIT = 15
TOP_K = 20


@spaces.GPU
def run_search(q: str) -> tuple[str, str]:
    """Synchronous ZeroGPU entry point.

    ZeroGPU runs this function in a separate worker process and expects a
    plain (non-async) callable. We drive the async retrieval pipeline with
    asyncio.run() inside, and load the model here so it lives in the worker
    that actually executes the search rather than the import-time process.
    """
    load_model()
    return asyncio.run(_search_async(q))


async def _search_async(q: str) -> tuple[str, str]:
    """Returns (meta_line_html, results_html)."""
    q = (q or "").strip()
    if len(q) < 3:
        return "", _notice("Type at least a few words describing what you need.")

    review_intent = qp.detect_review_intent(q)
    variants = qp.expand(q)

    async with httpx.AsyncClient(
        headers={"User-Agent": "paper-scout/0.1 (open-source research tool)"},
        follow_redirects=True,
    ) as client:
        tasks = []
        for i, v in enumerate(variants):
            tasks.append(arxiv.search(client, v, PER_SOURCE_LIMIT))
            tasks.append(openalex.search(client, v, PER_SOURCE_LIMIT))
            if i == 0:  # S2 rate-limits aggressively; primary variant only
                tasks.append(semantic_scholar.search(client, v, PER_SOURCE_LIMIT))
        if review_intent:
            tasks.append(openalex.search(client, variants[0], PER_SOURCE_LIMIT, reviews_only=True))

        nested = await asyncio.gather(*tasks, return_exceptions=True)

    papers = []
    for r in nested:
        if isinstance(r, list):
            papers.extend(r)

    papers = dedupe(papers)
    total = len(papers)

    ranked = await asyncio.to_thread(rank, q, papers, review_intent, TOP_K)

    meta = (
        f"<div class='ps-meta'>retrieved {total} &middot; showing {len(ranked)}"
        f" &middot; variants: {html.escape(' | '.join(variants))}"
        + ("<span class='ps-pill'>review mode</span>" if review_intent else "")
        + "</div>"
    )

    if not ranked:
        return meta, _notice(
            "No papers matched. Try fewer constraints or different phrasing — "
            "name the method or task rather than the project."
        )

    return meta, _render_cards(ranked)


def _notice(text: str) -> str:
    return f"<div class='ps-empty'>{html.escape(text)}</div>"


def _safe_url(u: str) -> str:
    """Only http(s) URLs may appear in hrefs; external APIs are untrusted."""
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


CSS = """
.gradio-container { max-width: 780px !important; margin: 0 auto !important; }
#ps-title h1 { font-size: 1.9rem; letter-spacing: -0.02em; margin-bottom: 0; }
#ps-title h1 .dot { color: #2549d8; }
#ps-tag { color: #5a6472; font-size: 0.92rem; margin-top: 2px; }
.ps-meta { font-family: ui-monospace, monospace; font-size: 0.78rem; color: #5a6472; margin: 6px 0; }
.ps-pill { color: #92500a; background: #fdf0d7; padding: 1px 8px; border-radius: 999px; margin-left: 6px; }
.ps-results { display: flex; flex-direction: column; gap: 12px; }
.ps-card { background: var(--background-fill-primary, #fff); border: 1px solid #dde2e9;
  border-radius: 10px; padding: 16px 18px 14px; position: relative; overflow: hidden; }
.ps-card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: #2549d8; opacity: var(--rel, 0.5); }
.ps-topline { display: flex; justify-content: space-between; gap: 12px;
  font-family: ui-monospace, monospace; font-size: 0.74rem; color: #5a6472; margin-bottom: 6px; }
.ps-srcs span { margin-right: 8px; }
.ps-rel { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.ps-gauge { width: 64px; height: 4px; background: #dde2e9; border-radius: 2px; overflow: hidden; display: inline-block; }
.ps-gauge i { display: block; height: 100%; background: #2549d8; width: calc(var(--rel, 0) * 100%); }
.ps-card h2 { font-size: 1.02rem; font-weight: 600; line-height: 1.4; margin: 0; }
.ps-card h2 a { color: inherit; text-decoration: none; }
.ps-card h2 a:hover { color: #2549d8; text-decoration: underline; }
.ps-badge { font-family: ui-monospace, monospace; font-size: 0.7rem; color: #92500a;
  background: #fdf0d7; border-radius: 4px; padding: 1px 7px; margin-left: 8px; }
.ps-byline { margin-top: 4px; font-size: 0.82rem; color: #5a6472; }
.ps-abs summary, .ps-abs-short { margin-top: 8px; font-size: 0.88rem; color: #333a44; cursor: pointer; }
.ps-abs p { font-size: 0.88rem; color: #333a44; }
.ps-pdf { font-family: ui-monospace, monospace; font-size: 0.76rem; color: #2549d8; }
.ps-empty { padding: 24px; border: 1px dashed #dde2e9; border-radius: 10px;
  color: #5a6472; font-size: 0.9rem; text-align: center; }
"""

EXAMPLES = [
    "review papers on llms",
    "papers on audio llms",
    "adversarial perturbations on images",
    "text to speech for low resource languages",
]

with gr.Blocks(css=CSS, title="Paper Scout") as demo:
    gr.HTML("<div id='ps-title'><h1>Paper Scout<span class='dot'>.</span></h1></div>"
            "<div id='ps-tag'>Describe what you're working on — get the papers you should read, "
            "ranked semantically. Sources: arXiv &middot; Semantic Scholar &middot; OpenAlex.</div>")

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

    meta_out = gr.HTML()
    results_out = gr.HTML()

    search_btn.click(run_search, inputs=query_box, outputs=[meta_out, results_out])
    query_box.submit(run_search, inputs=query_box, outputs=[meta_out, results_out])

if __name__ == "__main__":
    demo.launch()