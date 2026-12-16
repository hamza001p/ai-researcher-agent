
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.schemas.research_result import ResearchResult


class ResearchRequest(BaseModel):
    """Request schema for starting a research run."""

    model_config = ConfigDict(
        extra="forbid",
    )

    topic: str


class ResearchResponse(BaseModel):
    """Response schema for a saved research run."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )

    id: UUID
    topic: str
    result: ResearchResult
    created_at: datetime
