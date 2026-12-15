
from pydantic import BaseModel, ConfigDict, Field

from app.schemas.evidence_mapping import EvidenceSourceMapping
from app.schemas.synthesis import ResearchSynthesis


class ResearchResult(BaseModel):
    """Combines research synthesis with its source mappings."""

    model_config = ConfigDict(
        extra="forbid",
    )

    synthesis: ResearchSynthesis
    evidence_mappings: list[EvidenceSourceMapping] = Field(
        default_factory=list
    )
