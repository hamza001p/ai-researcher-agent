
import pytest
from pydantic import ValidationError

from app.schemas.citation import ResearchCitation
from app.schemas.source import PublicationAuthor


def test_research_citation_with_complete_metadata():
    citation = ResearchCitation(
        authors=[
            PublicationAuthor(
                given_name="John",
                family_name="Smith",
            )
        ],
        publication_year=2025,
        article_title="Artificial Intelligence in Healthcare",
        publication_name="Healthcare Research Journal",
        publisher="Example Publisher",
        volume="12",
        issue="3",
        page="120-135",
        doi="10.1234/example.2025",
        url="https://example.com/research",
    )

    assert citation.authors[0].given_name == "John"
    assert citation.authors[0].family_name == "Smith"
    assert citation.publication_year == 2025
    assert citation.article_title == (
        "Artificial Intelligence in Healthcare"
    )
    assert citation.publication_name == (
        "Healthcare Research Journal"
    )
    assert citation.publisher == "Example Publisher"
    assert citation.volume == "12"
    assert citation.issue == "3"
    assert citation.page == "120-135"
    assert citation.doi == "10.1234/example.2025"


def test_research_citation_allows_missing_optional_metadata():
    citation = ResearchCitation(
        article_title="Artificial Intelligence in Healthcare",
    )

    assert citation.authors == []
    assert citation.publication_year is None
    assert citation.publication_name is None
    assert citation.publisher is None
    assert citation.volume is None
    assert citation.issue is None
    assert citation.page is None
    assert citation.doi is None
    assert citation.url is None


def test_research_citation_rejects_missing_article_title():
    with pytest.raises(ValidationError):
        ResearchCitation()


def test_research_citation_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ResearchCitation(
            article_title="AI Research",
            unknown_field="unexpected",
        )


def test_research_citation_strips_whitespace():
    citation = ResearchCitation(
        article_title="  Artificial Intelligence Research  ",
        publication_name="  Research Journal  ",
    )

    assert citation.article_title == "Artificial Intelligence Research"
    assert citation.publication_name == "Research Journal"
