"""Citation graph rendering.

Server-side force-directed layout (networkx spring_layout) rendered to a
static SVG. This avoids the known Gradio limitation that <script> tags in
gr.HTML don't execute -- pure SVG with <a> links and <title> tooltips
gives an interactive-enough graph (clickable, hoverable) with zero JS.

Visual language:
  seeds        blue filled circles (your ranked results)
  foundational amber circles (shared ancestors your results cite)
  frontier     green circles (recent work citing your results)
Node radius scales with log(citation count). Edge direction: citer -> cited.
"""

from __future__ import annotations

import html
import math

import networkx as nx

_W, _H = 780, 560
_PAD = 46

_ROLE_FILL = {"seed": "#3b63f6", "foundational": "#d97706", "frontier": "#059669"}


def _radius(citation_count: int | None) -> float:
    c = max(citation_count or 0, 0)
    return 6.0 + 2.2 * math.log10(c + 1)


def _short(title: str, n: int = 28) -> str:
    return title if len(title) <= n else title[: n - 1] + "\u2026"


def render_graph_svg(result: dict) -> str:
    """result: output of build_citation_map (with seeds/edges). Returns an
    SVG string, or "" if there is nothing meaningful to draw."""
    seeds = result.get("seeds") or []
    foundational = result.get("foundational") or []
    frontier = result.get("frontier") or []
    edges = result.get("edges") or []

    if not seeds or not edges or not (foundational or frontier):
        return ""

    nodes: dict[str, dict] = {}
    for s in seeds:
        nodes[s["id"]] = {
            "title": s.get("title", ""),
            "role": "seed",
            "url": s.get("url", ""),
            "citation_count": None,
        }
    for e in foundational:
        nodes[e["id"]] = {
            "title": e.get("title", ""),
            "role": "foundational",
            "url": e.get("url", ""),
            "citation_count": e.get("citation_count"),
        }
    for e in frontier:
        nodes[e["id"]] = {
            "title": e.get("title", ""),
            "role": "frontier",
            "url": e.get("url", ""),
            "citation_count": e.get("citation_count"),
        }

    g = nx.Graph()
    g.add_nodes_from(nodes.keys())
    used_edges = []
    for e in edges:
        if e["source"] in nodes and e["target"] in nodes:
            g.add_edge(e["source"], e["target"])
            used_edges.append(e)
    if not used_edges:
        return ""

    pos = nx.spring_layout(
        g, k=1.6 / math.sqrt(max(len(nodes), 2)), seed=42, iterations=120
    )

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)

    def sx(x: float) -> float:
        return _PAD + (x - x0) / (x1 - x0 + 1e-9) * (_W - 2 * _PAD)

    def sy(y: float) -> float:
        return _PAD + (y - y0) / (y1 - y0 + 1e-9) * (_H - 2 * _PAD)

    parts = [
        f'<svg viewBox="0 0 {_W} {_H}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;height:auto;background:transparent;font-family:ui-monospace,monospace">'
    ]

    # edges under nodes
    for e in used_edges:
        ax, ay = sx(pos[e["source"]][0]), sy(pos[e["source"]][1])
        bx, by = sx(pos[e["target"]][0]), sy(pos[e["target"]][1])
        dash = ' stroke-dasharray="4 3"' if e["kind"] == "cited_by" else ""
        parts.append(
            f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
            f'stroke="#8a93a6" stroke-opacity="0.45" stroke-width="1.2"{dash}/>'
        )

    # nodes with links + tooltips + labels
    for nid, n in nodes.items():
        x, y = sx(pos[nid][0]), sy(pos[nid][1])
        r = _radius(n["citation_count"]) if n["role"] != "seed" else 7.5
        fill = _ROLE_FILL[n["role"]]
        title_esc = html.escape(n["title"])
        label = html.escape(_short(n["title"]))
        circle = (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" '
            f'fill-opacity="0.88" stroke="#ffffff" stroke-width="1.4">'
            f"<title>{title_esc}</title></circle>"
            f'<text x="{x:.1f}" y="{y + r + 11:.1f}" text-anchor="middle" '
            f'font-size="8.5" fill="currentColor" fill-opacity="0.75">{label}</text>'
        )
        url = (n.get("url") or "").strip()
        if url.lower().startswith(("http://", "https://")):
            parts.append(
                f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{circle}</a>'
            )
        else:
            parts.append(circle)

    # legend
    legend = [
        ("seed = your results", "seed"),
        ("foundational", "foundational"),
        ("frontier", "frontier"),
    ]
    lx = _PAD
    for text, role in legend:
        parts.append(
            f'<circle cx="{lx}" cy="18" r="5" fill="{_ROLE_FILL[role]}"/>'
            f'<text x="{lx + 10}" y="21" font-size="9.5" fill="currentColor" fill-opacity="0.8">{text}</text>'
        )
        lx += 12 + 7.2 * len(text) + 18

    parts.append("</svg>")
    return "".join(parts)
