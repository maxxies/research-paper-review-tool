"""HyDE (Hypothetical Document Embeddings) with a small local LLM.

The problem this solves: user queries ("I'm testing how perturbations to
spectrograms affect ASR robustness") don't look like abstracts, so both
keyword retrieval and embedding similarity suffer from the query/document
style mismatch. HyDE bridges it: a tiny instruction model writes the
abstract of a *hypothetical* paper that would answer the query, and the
pipeline uses that synthetic abstract in two ways:

  1. Its embedding is averaged with the query embedding for bi-encoder
     ranking (abstracts match abstracts far better than questions do).
  2. Salient phrases extracted from it become extra retrieval variants,
     injecting field-appropriate vocabulary the user didn't type.

Model: Qwen2.5-0.5B-Instruct (~1GB fp16). Free, local, fast on GPU,
acceptable on CPU. Every step degrades gracefully: if generation fails
for any reason, the pipeline runs exactly as before.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np

_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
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


def hypothetical_abstract(query: str) -> str:
    """Generate a ~120-word hypothetical abstract for the query.

    Returns "" on any failure so callers can skip HyDE cleanly.
    """
    if not load_hyde():
        return ""
    try:
        import torch

        messages = [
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
        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = _tokenizer(prompt, return_tensors="pt").to(_lm.device)
        with torch.no_grad():
            out = _lm.generate(
                **inputs,
                max_new_tokens=_MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=_tokenizer.eos_token_id,
            )
        text = _tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        text = re.sub(r"\s+", " ", text).strip()
        # Guard against degenerate output
        if len(text.split()) < 20:
            return ""
        return text
    except Exception:
        return ""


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


def _candidate_phrases(text: str) -> list[str]:
    """1-3-gram candidates from the hypothetical abstract."""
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
    hyde_doc: str,
    encode: Callable[[list[str]], np.ndarray],
    top_n: int = 2,
    existing: list[str] | None = None,
) -> list[str]:
    """KeyBERT-style: pick the hypothetical abstract's phrases whose
    embeddings sit closest to the query embedding. These become extra
    retrieval variants carrying field vocabulary the user didn't type.

    encode: a callable returning L2-normalized embeddings (the bi-encoder).
    """
    if not hyde_doc:
        return []
    cands = _candidate_phrases(hyde_doc)
    if not cands:
        return []
    existing_set = {e.lower() for e in (existing or [])}
    cands = [c for c in cands if c not in existing_set][:80]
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
            # avoid near-duplicates of already-picked phrases
            if any(c in p or p in c for p in picked):
                continue
            picked.append(c)
            if len(picked) >= top_n:
                break
        return picked
    except Exception:
        return []
