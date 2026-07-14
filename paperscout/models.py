from pydantic import BaseModel, Field


class Paper(BaseModel):
    title: str
    abstract: str = ""
    url: str = ""
    pdf_url: str = ""
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    source: str = ""  # arxiv | semantic_scholar | openalex | crossref | europepmc
    doi: str = ""
    citation_count: int | None = None
    is_review: bool = False
    score: float = 0.0  # filled in by the ranker
    openalex_id: str = ""  # e.g. W2741809807 (for the citation map)
    referenced_works: list[str] = Field(
        default_factory=list
    )  # OpenAlex IDs this paper cites


class SearchResponse(BaseModel):
    query: str
    cleaned_query: str
    variants: list[str]
    review_intent: bool
    total_retrieved: int
    results: list[Paper]
