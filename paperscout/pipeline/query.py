"""Query understanding: cleaning, intent detection, and expansion.

This is the highest-leverage part of the pipeline. The semantic ranker can
only rank what the source APIs return, so we send several keyword-friendly
variants of the user's query to maximise recall, while keeping the full
natural-language query for embedding-based ranking.

Everything here is deterministic and free -- no LLM calls.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Filler phrases people type that keyword APIs choke on
# ---------------------------------------------------------------------------
_FILLER_PATTERNS = [
    r"^\s*(hi|hey|hello)[,.!\s]+",
    r"\b(i need|i want|i am looking for|i'?m looking for|looking for)\b",
    r"\b(i am|i'?m)\s+(testing|exploring|building|working on|studying|investigating|researching)\b",
    r"\b(find me|show me|give me|get me|search for|search)\b",
    r"\b(can you|could you|please)\b",
    r"\b(some|any|a few|the latest|recent|new)\b",
    r"\b(papers?|articles?|publications?|works?|literature|research)\s+(on|about|regarding|related to|for)\b",
    r"\b(papers?|articles?|publications?)\b",
]

_REVIEW_TERMS = re.compile(
    r"\b(review|survey|systematic review|meta[- ]?analysis|state of the art|sota|overview)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "for", "to", "with", "and", "or",
    "using", "based", "about", "via", "by", "from", "into", "that", "this",
    "is", "are", "be", "as", "at", "its", "their", "how", "what", "which",
}

# Small domain synonym map for common ML/audio/vision phrasings.
# Deliberately conservative: only expansions that rarely hurt precision.
_SYNONYMS: dict[str, list[str]] = {
    "audio llms": ["large audio language models", "audio language models", "speech language models"],
    "audio llm": ["large audio language models", "audio language models"],
    "llms": ["large language models"],
    "llm": ["large language model"],
    "asr": ["automatic speech recognition", "speech recognition"],
    "tts": ["text to speech", "speech synthesis"],
    "mt": ["machine translation"],
    "perturbations on images": ["adversarial perturbations images", "image corruption robustness"],
    "image perturbations": ["adversarial perturbations", "image corruption robustness"],
    "audio perturbations": ["adversarial audio perturbations", "audio corruption robustness"],
    "vlms": ["vision language models"],
    "vlm": ["vision language model"],
    "rl": ["reinforcement learning"],
    "nlp": ["natural language processing"],
    "gan": ["generative adversarial network"],
    "gans": ["generative adversarial networks"],
    "diffusion": ["diffusion models"],
    "rag": ["retrieval augmented generation"],
    "low resource languages": ["low-resource languages", "under-resourced languages"],
}


def detect_review_intent(query: str) -> bool:
    return bool(_REVIEW_TERMS.search(query))


def clean_query(query: str) -> str:
    """Strip conversational filler so keyword APIs get dense terms."""
    q = query.strip().lower()
    for pat in _FILLER_PATTERNS:
        q = re.sub(pat, " ", q)
    q = re.sub(r"[^\w\s-]", " ", q)
    q = re.sub(r"\b\w\b", " ", q)  # stray single chars (e.g. the m from i'm)
    q = re.sub(r"\s+", " ", q).strip()
    return q or query.strip().lower()


def strip_review_terms(query: str) -> str:
    """Remove review/survey words from the retrieval query.

    'review papers on llms' should retrieve broadly about LLMs; the
    review filter is applied afterwards as a hard/soft filter.
    """
    q = _REVIEW_TERMS.sub(" ", query)
    return re.sub(r"\s+", " ", q).strip() or query


def keywords(query: str, max_terms: int = 8) -> str:
    toks = [t for t in query.split() if t not in _STOPWORDS]
    return " ".join(toks[:max_terms])


def expand(query: str) -> list[str]:
    """Return a small set of retrieval variants (2-4) for the source APIs."""
    cleaned = clean_query(query)
    core = strip_review_terms(cleaned)

    variants: list[str] = []

    def add(v: str) -> None:
        v = v.strip()
        if v and v not in variants:
            variants.append(v)

    add(core)
    add(keywords(core))

    # synonym expansion: longest-phrase-first replacement
    for phrase in sorted(_SYNONYMS, key=len, reverse=True):
        if phrase in core:
            for alt in _SYNONYMS[phrase]:
                add(core.replace(phrase, alt))
            break  # one phrase expansion is enough to stay cheap

    return variants[:4]
