"""HyDE (Hypothetical Document Embeddings) + query decomposition with a
local instruction model.

The problem this solves: user queries ("I'm testing how perturbations to
spectrograms affect ASR robustness") don't look like abstracts, so both
keyword retrieval and embedding similarity suffer from the query/document
style mismatch. This module bridges it three ways:

  1. Multi-HyDE: the model writes 2 hypothetical abstracts answering the
     query (one greedy, one sampled). Their embeddings are averaged with
     the query embedding for bi-encoder ranking -- abstract-shaped vectors
     match real abstracts far better than question-shaped ones.
  2. Salient phrases extracted from the hypothetical abstracts become
     extra retrieval variants, injecting field vocabulary the user
     didn't type.
  3. Sub-query decomposition: complex questions often span several bodies
     of literature; the model splits them into focused search queries.

Model: Qwen2.5-3B-Instruct (~6GB fp16 on GPU). Every step degrades
gracefully: on any failure the pipeline runs exactly as without it.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np

_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
_MAX_NEW_TOKENS = 180

_tokenizer = None
_lm = None

_STOP = {
    "a",
    "an",
    "the",
    "of",
    "on",
    "in",
    "for",
    "to",
    "with",
    "and",
    "or",
    "we",
    "our",
    "this",
    "that",
    "these",
    "is",
    "are",
    "be",
    "as",
    "by",
    "using",
    "based",
    "propose",
    "present",
    "paper",
    "results",
    "show",
    "study",
    "approach",
    "method",
    "methods",
    "abstract",
    "however",
}

_HARD_STOP = {
    "we",
    "our",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "they",
    "paper",
    "study",
    "abstract",
    "propose",
    "present",
    "show",
    "however",
    "results",
    "experiments",
    "findings",
    "demonstrate",
    "investigate",
}


def load_hyde() -> bool:
    """Load the generator once per worker. Returns False if unavailable."""
    global _tokenizer, _lm
    if _lm is not None:
        return True
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        _lm = AutoModelForCausalLM.from_pretrained(
            _MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            _lm = _lm.to("cuda")
        _lm.eval()
        return True
    except Exception:
        _tokenizer = None
        _lm = None
        return False


def _generate(
    messages: list[dict], max_new_tokens: int = _MAX_NEW_TOKENS, sample: bool = False
) -> str:
    """Single chat generation; '' on any failure."""
    if not load_hyde():
        return ""
    try:
        import torch

        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = _tokenizer(prompt, return_tensors="pt").to(_lm.device)
        kwargs: dict = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=_tokenizer.eos_token_id,
        )
        if sample:
            kwargs.update(do_sample=True, temperature=0.8, top_p=0.9)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None)
        with torch.no_grad():
            out = _lm.generate(**inputs, **kwargs)
        text = _tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return re.sub(r"\s+", " ", text).strip()
    except Exception:
        return ""


def _abstract_messages(query: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": (
                "You write realistic academic paper abstracts. "
                "Respond with the abstract text only -- no title, no preamble."
            ),
        },
        {
            "role": "user",
            "content": (
                "Write a 100-130 word abstract of a research paper that directly "
                f"addresses the following need, using the technical vocabulary of the field:\n\n{query}"
            ),
        },
    ]


def hypothetical_abstracts(query: str, n: int = 2) -> list[str]:
    """Multi-HyDE: up to n hypothetical abstracts (first greedy, later
    sampled for diversity). Averaging their embeddings downstream smooths
    out any single generation's idiosyncrasies. [] if model unavailable."""
    docs: list[str] = []
    for i in range(n):
        text = _generate(_abstract_messages(query), sample=(i > 0))
        if len(text.split()) >= 20:
            docs.append(text)
    return docs


def sub_queries(query: str, n: int = 3) -> list[str]:
    """Decompose the query into up to n focused literature-search queries.
    Complex questions often span several bodies of literature that no
    single keyword string hits."""
    text = _generate(
        [
            {
                "role": "system",
                "content": (
                    "You decompose research questions into focused literature-search "
                    "queries. Output ONLY the queries, one per line, 3-8 words each, "
                    "no numbering, no commentary."
                ),
            },
            {
                "role": "user",
                "content": f"Decompose into {n} search queries:\n\n{query}",
            },
        ],
        max_new_tokens=80,
    )
    if not text:
        return []
    lines = [
        re.sub(r"^[\d\.\-\*\)\s]+", "", ln).strip().lower() for ln in text.split("\n")
    ]
    out: list[str] = []
    for ln in lines:
        words = ln.split()
        if 2 <= len(words) <= 10 and ln not in out:
            out.append(ln)
    return out[:n]


def _candidate_phrases(text: str) -> list[str]:
    """1-3-gram candidates from hypothetical abstracts."""
    words = [w for w in re.findall(r"[a-z][a-z0-9-]+", text.lower())]
    cands: set[str] = set()
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            gram = words[i : i + n]
            if gram[0] in _STOP or gram[-1] in _STOP:
                continue
            if any(w in _HARD_STOP for w in gram):
                continue
            cands.add(" ".join(gram))
    return list(cands)


def salient_phrases(
    query: str,
    hyde_docs: list[str] | str,
    encode: Callable[[list[str]], np.ndarray],
    top_n: int = 2,
    existing: list[str] | None = None,
) -> list[str]:
    """KeyBERT-style: pick phrases from the hypothetical abstracts whose
    embeddings sit closest to the query embedding. These become extra
    retrieval variants carrying field vocabulary the user didn't type."""
    if isinstance(hyde_docs, str):
        hyde_docs = [hyde_docs] if hyde_docs else []
    text = " ".join(hyde_docs)
    if not text:
        return []
    cands = _candidate_phrases(text)
    if not cands:
        return []
    existing_set = {e.lower() for e in (existing or [])}
    cands = [c for c in cands if c not in existing_set][:120]
    if not cands:
        return []
    try:
        q_emb = encode([query])
        c_emb = encode(cands)
        sims = (c_emb @ q_emb.T).ravel()
        order = np.argsort(-sims)
        picked: list[str] = []
        for i in order:
            c = cands[i]
            if any(c in p or p in c for p in picked):
                continue
            picked.append(c)
            if len(picked) >= top_n:
                break
        return picked
    except Exception:
        return []
