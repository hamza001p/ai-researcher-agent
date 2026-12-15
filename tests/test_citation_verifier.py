import pytest

from app.schemas.citation import ResearchCitation
from app.schemas.source import PublicationAuthor, SourceVerification
from app.services.citation_verifier import (
    compare_citation_metadata,
    verify_citation,
)


def create_citation(**overrides):
    data = {
        "authors": [
            PublicationAuthor(
                given_name="John",
                family_name="Smith",
            )
        ],
        "publication_year": 2024,
        "article_title": "AI in Healthcare",
        "publication_name": "Healthcare Journal",
        "volume": "12",
        "issue": "3",
        "page": "120-135",
        "doi": "10.1234/example",
        "url": "https://example.com/article",
    }

    data.update(overrides)

    return ResearchCitation(**data)


def create_crossref_result(**overrides):
    data = {
        "verification_status": "metadata_matched",
        "verification_method": "doi",
        "doi": "10.1234/example",
        "matched_title": "AI in Healthcare",
        "publication_name": "Healthcare Journal",
        "publisher": "Example Publisher",
        "publication_year": 2024,
        "authors": [
            PublicationAuthor(
                given_name="John",
                family_name="Smith",
            )
        ],
        "volume": "12",
        "issue": "3",
        "page": "120-135",
        "title_match_score": 1.0,
        "verification_note": "Metadata matched.",
    }

    data.update(overrides)

    return SourceVerification(**data)


def test_compare_matching_citation_metadata():
    citation = create_citation()
    crossref = create_crossref_result()

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert missing == []
    assert mismatched == []


def test_compare_detects_missing_metadata():
    citation = create_citation(
        authors=[],
        publication_year=None,
        publication_name=None,
        volume=None,
        issue=None,
        page=None,
        doi=None,
    )

    crossref = create_crossref_result()

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert "authors" in missing
    assert "publication_year" in missing
    assert "publication_name" in missing
    assert "volume" in missing
    assert "issue" in missing
    assert "page" in missing
    assert "doi" in missing
    assert mismatched == []


def test_compare_detects_mismatched_metadata():
    citation = create_citation(
        publication_year=2023,
        publication_name="Different Journal",
        volume="10",
        page="50-60",
    )

    crossref = create_crossref_result()

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert missing == []
    assert "publication_year" in mismatched
    assert "publication_name" in mismatched
    assert "volume" in mismatched
    assert "page" in mismatched


def test_compare_detects_mismatched_authors():
    citation = create_citation(
        authors=[
            PublicationAuthor(
                given_name="Jane",
                family_name="Doe",
            )
        ]
    )

    crossref = create_crossref_result()

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert missing == []
    assert "authors" in mismatched


def test_missing_crossref_metadata_is_not_mismatch():
    citation = create_citation()

    crossref = create_crossref_result(
        publication_name=None,
        publication_year=None,
        authors=[],
    )

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert missing == []
    assert "publication_name" not in mismatched
    assert "publication_year" not in mismatched
    assert "authors" not in mismatched


def test_verify_citation_using_doi(monkeypatch):
    citation = create_citation()

    expected = create_crossref_result()

    monkeypatch.setattr(
        "app.services.citation_verifier.verify_source",
        lambda source: expected,
    )

    result = verify_citation(citation)

    assert result.crossref_verification == expected
    assert result.missing_metadata_fields == []
    assert result.mismatched_metadata_fields == []


def test_verify_citation_using_url_when_doi_missing(monkeypatch):
    citation = create_citation(doi=None)

    captured = {}

    expected = create_crossref_result(
        verification_method="title",
    )

    def fake_verify_source(source):
        captured["source"] = source
        return expected

    monkeypatch.setattr(
        "app.services.citation_verifier.verify_source",
        fake_verify_source,
    )

    result = verify_citation(citation)

    assert str(captured["source"].url) == citation.url
    assert result.crossref_verification == expected


def test_verify_citation_rejects_invalid_input():
    with pytest.raises(
        ValueError,
        match="Citation must be a ResearchCitation instance",
    ):
        verify_citation("invalid")


def test_verify_citation_requires_doi_or_url():
    citation = create_citation(
        doi=None,
        url=None,
    )

    with pytest.raises(
        ValueError,
        match="Citation must contain a DOI or source URL",
    ):
        verify_citation(citation)

def test_doi_resolver_url_matches_bare_crossref_doi():
    citation = create_citation(
        doi="https://doi.org/10.1234/example",
    )

    crossref = create_crossref_result(
        doi="10.1234/example",
    )

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert "doi" not in missing
    assert "doi" not in mismatched


def test_doi_comparison_is_case_insensitive():
    citation = create_citation(
        doi="10.1234/EXAMPLE",
    )

    crossref = create_crossref_result(
        doi="10.1234/example",
    )

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert "doi" not in missing
    assert "doi" not in mismatched


def test_different_dois_are_flagged():
    citation = create_citation(
        doi="10.1234/another",
    )

    crossref = create_crossref_result(
        doi="10.1234/example",
    )

    missing, mismatched = compare_citation_metadata(
        citation,
        crossref,
    )

    assert "doi" not in missing
    assert "doi" in mismatched