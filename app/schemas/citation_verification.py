from pydantic import BaseModel, ConfigDict, Field

from app.schemas.source import SourceVerification


class CitationVerification(BaseModel):
    """Stores citation metadata verification results."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    crossref_verification: SourceVerification
    missing_metadata_fields: list[str] = Field(
        default_factory=list
    )
    mismatched_metadata_fields: list[str] = Field(
        default_factory=list
    )