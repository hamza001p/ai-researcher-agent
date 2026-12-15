
from pydantic import BaseModel, ConfigDict, Field

from app.schemas.source import PublicationAuthor


class ResearchCitation(BaseModel):
    """Stores bibliographic metadata for an APA 7 citation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )
    authors: list[PublicationAuthor] = Field(default_factory=list)
    publication_year: int | None = None
    article_title: str
    publication_name: str | None = None
    publisher: str | None = None
    volume: str | None = None
    issue: str | None = None
    page: str | None = None
    doi: str | None = None
    url: str | None = None
