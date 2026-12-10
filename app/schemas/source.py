
from typing import Literal
from app.schemas.content import RetrievedContent

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from app.schemas.research_quality import ResearchQualityAssessment


class SearchResult(BaseModel):
    """Represents one web search result."""

    model_config = ConfigDict(extra="ignore")

    title: str
    url: HttpUrl
    content: str
    score: float = Field(ge=0, le=1)


class WebSearchResponse(BaseModel):
    """Represents the complete web search response."""

    query: str
    results: list[SearchResult]


class SourceEvaluation(BaseModel):
    """Stores preliminary source evaluation."""

    model_config = ConfigDict(extra="forbid")

    title: str
    domain: str
    relevance_level: str
    source_category: Literal[
        "academic_or_official_candidate",
        "research_candidate",
        "general_web",
    ]
    credibility_indicators: list[str]
    verification_status: str
    requires_manual_verification: bool


class SourceVerification(BaseModel):
    """Stores publication metadata verification results."""

    model_config = ConfigDict(extra="forbid")

    verification_status: str
    verification_method: str
    doi: str | None = None
    matched_title: str | None = None
    publication_name: str | None = None
    publisher: str | None = None
    publication_year: int | None = None
    title_match_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    verification_note: str


class ResearchSourceResult(BaseModel):
    """Stores source information and its quality assessment."""

    search_query: str
    source: SearchResult
    evaluation: SourceEvaluation
    verification: SourceVerification
    quality_assessment: ResearchQualityAssessment | None = None
    retrieved_content: RetrievedContent | None = None


class RankedResearchSource(BaseModel):
    """A research source with its calculated ranking."""

    model_config = ConfigDict(extra="forbid")

    research_source: ResearchSourceResult

    ranking_score: float = Field(ge=0, le=100)

    ranking_label: Literal[
        "high_priority",
        "medium_priority",
        "low_priority",
    ]

    ranking_breakdown: dict[str, float]

    requires_manual_review: bool
