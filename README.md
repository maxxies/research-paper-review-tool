---
title: Paper Scout
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: "5.12.0"
app_file: app.py
pinned: false
---

# Paper Scout

Semantic research paper search over free public repositories. Describe a topic, a project, or a methodology in plain language — get a ranked reading list, plus an on-demand citation map of the foundational and frontier works around it. Zero paid APIs. Everything runs on free infrastructure.

**Sources:** arXiv · Semantic Scholar · OpenAlex · Crossref · Europe PMC — all free. Optional env vars: `S2_API_KEY` (better Semantic Scholar reliability), `OPENALEX_MAILTO` (OpenAlex/Crossref polite pools).

**Models (all local, free):** Qwen2.5-3B-Instruct (multi-HyDE + sub-query decomposition) · BAAI/bge-large-en-v1.5 (bi-encoder retrieval ranking) · BAAI/bge-reranker-large (cross-encoder reranking). ~9 GB on GPU; every model degrades to CPU.

## System architecture

```mermaid
flowchart TD
    Q[/"user query<br/>(natural language, any length)"/] --> INT["intent detection<br/>(review / survey mode)"]
    Q --> HYDE["multi-HyDE: Qwen2.5-3B writes 2<br/>hypothetical abstracts answering the query"]
    Q --> SUBQ["sub-query decomposition<br/>(Qwen2.5-3B, complex questions span<br/>several literatures)"]
    SUBQ --> V
    Q --> EXP["clean + expand<br/>(filler stripping, synonym map)"]
    HYDE --> PHR["salient phrase extraction<br/>(KeyBERT-style, bi-encoder scored)"]
    EXP --> V["retrieval variants"]
    PHR --> V

    V --> ARX[arXiv]
    V --> OA[OpenAlex]
    V --> S2[Semantic Scholar]
    V --> CR[Crossref]
    V --> PMC[Europe PMC]

    ARX --> DD["dedupe + merge<br/>(DOI / normalized title)"]
    OA --> DD
    S2 --> DD
    CR --> DD
    PMC --> DD

    DD --> BI["stage 1 — bi-encoder shortlist<br/>bge-large cosine, query ⊕ HyDE embeddings<br/>top 100"]
    HYDE -. "embedding averaged<br/>with query" .-> BI
    DD --> PRF["pseudo-relevance feedback:<br/>mine top abstracts for field phrases,<br/>one more retrieval wave"]
    PRF --> DD
    BI --> CE["stage 2 — cross-encoder rerank<br/>bge-reranker scores (query, abstract) jointly"]
    Q -. "original query" .-> CE
    CE --> BOOST["review boost / filter<br/>no-abstract penalty"]
    BOOST --> OUT[/"top 30 ranked papers"/]
```

### Why two query representations

Keyword APIs choke on long descriptions; embedding models thrive on them. So retrieval gets short keyword **variants** while ranking gets the **full natural-language query**. HyDE strengthens both paths: the hypothetical abstract's *embedding* improves ranking (abstract-shaped vectors match real abstracts better than question-shaped ones), and its *salient phrases* improve retrieval (field vocabulary the user didn't type). If HyDE generation fails for any reason, the pipeline silently runs without it.

### Why bi-encoder + cross-encoder

The bi-encoder embeds query and documents independently — fast, scales to hundreds of papers, but can only compare pre-computed vectors. The cross-encoder reads each (query, abstract) pair through one transformer jointly — far more accurate, too slow for everything. Standard retrieve-then-rerank: bi-encoder builds a top-100 shortlist, cross-encoder produces the final order. The cross-encoder scores against the original query, not the HyDE abstract, because query–document pairs are its training distribution.

## Citation map

Built on demand from the ranked results already in session state — no re-search. The top 10 results are resolved in the OpenAlex citation graph and rendered as a force-directed SVG graph (server-side networkx layout — clickable nodes, hover tooltips, node size ∝ log citations) above the foundational/frontier lists:

```mermaid
flowchart LR
    R["top-10 ranked results<br/>(cached in session)"] --> RES["resolve in OpenAlex<br/>(stored ID → DOI → title)"]
    RES --> F["FOUNDATIONAL<br/>works cited by ≥2 of your results<br/>(shared ancestors — read first)"]
    RES --> FR["FRONTIER<br/>recent works citing your results<br/>(where the conversation is going)"]
```

A paper cited by four of your top results is almost certainly a shared ancestor worth reading before any of them; a 2026 paper citing three of them sits at the current edge of the topic.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

First run downloads the three models (~1.2 GB total) into the local HF cache. Optional env vars: `S2_API_KEY`, `OPENALEX_MAILTO`.

## Deploy on Hugging Face Spaces

Runs as a Gradio Space. On ZeroGPU hardware, the `@spaces.GPU`-decorated search function receives GPU inside its call; on CPU basic everything still works (slower generation). Set the env vars under Settings → Variables and secrets.

## Configuration

`PER_SOURCE_LIMIT` (40) and `TOP_K` (30) in `app.py`; `RERANK_POOL` (100) in `paperscout/pipeline/ranker.py`. Raising `PER_SOURCE_LIMIT` past ~50 tends to hurt: keyword APIs return increasingly off-topic tail results that dilute the shortlist.

## Design notes / known limits

Ranking is abstract-only — conclusions would require PDF downloads, skipped deliberately since abstracts summarize conclusions in practice. Retrieval remains the recall ceiling: the ranker can only order what the keyword APIs return, which is exactly what the HyDE phrases and the synonym map in `paperscout/pipeline/query.py` exist to widen. Sources fail independently and gracefully; the meta line shows per-source counts and explicit error codes (e.g. `semantic_scholar: HTTP 403`) so auth and rate-limit problems are visible rather than silent. The variant list in the meta line annotates provenance: `*` HyDE-derived, `†` sub-query decomposition, `‡` pseudo-relevance feedback. Query history is session-scoped (free, no storage); persistent history would append to a private HF Dataset via `HF_TOKEN` — free, ~30 lines, add when session scope feels insufficient.