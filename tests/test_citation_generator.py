
import pytest

from app.schemas.citation import ResearchCitation
from app.schemas.source import PublicationAuthor
from app.services.citation_generator import (
    format_authors,
    generate_apa_citation,
)


def test_generate_apa_citation_with_complete_metadata():
    citation = ResearchCitation(
        authors=[
            PublicationAuthor(
                given_name="John Michael",
                family_name="Smith",
            ),
            PublicationAuthor(
                given_name="Sarah",
                family_name="Johnson",
            ),
        ],
        publication_year=2025,
        article_title="Artificial Intelligence in Healthcare",
        publication_name="Healthcare Research Journal",
        volume="12",
        issue="3",
        page="120-135",
        doi="10.1234/example.2025",
        url="https://example.com/research",
    )

    result = generate_apa_citation(citation)

    assert result == (
        "Smith, J. M., & Johnson, S. (2025). "
        "Artificial Intelligence in Healthcare. "
        "*Healthcare Research Journal, 12*(3), 120-135. "
        "https://doi.org/10.1234/example.2025"
    )


def test_generate_citation_without_author_or_year():
    citation = ResearchCitation(
        article_title="AI Research in Healthcare",
    )

    result = generate_apa_citation(citation)

    assert result == "AI Research in Healthcare. (n.d.)."


def test_generate_citation_prefers_doi_over_url():
    citation = ResearchCitation(
        article_title="AI Research",
        doi="10.1234/example",
        url="https://example.com/article",
    )

    result = generate_apa_citation(citation)

    assert "https://doi.org/10.1234/example" in result
    assert "https://example.com/article" not in result


def test_generate_citation_uses_url_when_doi_missing():
    citation = ResearchCitation(
        article_title="AI Research",
        url="https://example.com/article",
    )

    result = generate_apa_citation(citation)

    assert result.endswith("https://example.com/article")


def test_generate_citation_handles_missing_publication_details():
    citation = ResearchCitation(
        authors=[
            PublicationAuthor(
                given_name="John",
                family_name="Smith",
            )
        ],
        publication_year=2025,
        article_title="AI Research",
    )

    result = generate_apa_citation(citation)

    assert result == "Smith, J. (2025). AI Research."


def test_generate_citation_preserves_title_capitalization():
    citation = ResearchCitation(
        article_title="AI Research Using NASA Data",
    )

    result = generate_apa_citation(citation)

    assert "AI Research Using NASA Data" in result


def test_format_authors_handles_21_or_more_authors():
    authors = [
        PublicationAuthor(
            given_name=f"Author{i}",
            family_name=f"Family{i}",
        )
        for i in range(21)
    ]

    result = format_authors(authors)

    assert result.startswith("Family0, A.")
    assert ", ... " in result
    assert result.endswith("Family20, A.")


def test_generate_citation_rejects_invalid_input():
    with pytest.raises(ValueError):
        generate_apa_citation("not a citation")
