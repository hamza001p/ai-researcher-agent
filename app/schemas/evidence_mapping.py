from pydantic import BaseModel, ConfigDict

from app.schemas.citation import ResearchCitation
from app.schemas.citation_verification import CitationVerification


class EvidenceSourceMapping(BaseModel):
    """Maps retrieved evidence to its source and citation details."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    evidence_id: str
    source_title: str
    source_url: str
    citation: ResearchCitation
    apa_citation: str | None = None
    citation_verification: CitationVerification | None = None