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

Semantic research paper search over free public repositories. Describe a topic, a project, or a methodology in plain language — get a ranked reading list. Zero paid APIs, zero LLM calls, CPU-only.

**Sources:** arXiv · Semantic Scholar · OpenAlex (all free, no API keys)

**Ranking:** `all-MiniLM-L6-v2` sentence embeddings (full precision, run locally on CPU)

## How it works

```
query
 ├─ intent detection ......... "review papers on X" → review mode
 ├─ clean + expand ........... 2–4 keyword variants (retrieval recall)
 ├─ parallel retrieval ....... arXiv + Semantic Scholar + OpenAlex
 ├─ dedupe ................... by DOI / normalized title, merge metadata
 ├─ semantic rank ............ full query embedded vs title+abstract
 │                             (+0.15 boost for surveys in review mode,
 │                              hard filter when ≥5 reviews retrieved)
 └─ top-k results
```

Keyword variants go to the source APIs (which choke on long descriptions); the original natural-language query is what gets embedded for ranking — so descriptive queries like *"I'm testing how perturbations to spectrograms affect ASR robustness"* work well.

## Run locally

```bash
pip install -r requirements.txt
python app.py
# open the local URL Gradio prints
```

Optional: set `OPENALEX_MAILTO=you@example.com` to join OpenAlex's polite pool.


## Notes

- Abstract-only ranking (conclusions would require PDF downloads — skipped deliberately).
- Semantic Scholar's unauthenticated pool rate-limits; failures degrade gracefully.
- Query expansion lives in `paperscout/pipeline/query.py` — the synonym map is the main lever for recall.
