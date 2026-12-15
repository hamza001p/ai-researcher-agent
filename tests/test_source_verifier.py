from app.schemas.source import SearchResult
from app.services.source_verifier import (
    verify_source,
    calculate_title_similarity,
)


def create_source(title, url, content=""):
    return SearchResult(
        title=title,
        url=url,
        content=content,
        score=0.90,
    )


def test_title_similarity():
    score = calculate_title_similarity(
        "Artificial Intelligence in Healthcare",
        "Artificial Intelligence in Healthcare",
    )

    assert score == 1.0


def test_verify_source_using_doi(monkeypatch):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://doi.org/10.1234/example.2024",
    )

    fake_metadata = {
        "message": {
            "DOI": "10.1234/example.2024",
            "title": ["Artificial Intelligence in Healthcare"],
            "container-title": ["Healthcare Research Journal"],
            "publisher": "Example Publisher",
            "published-print": {
                "date-parts": [[2024, 5, 10]]
            },
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.verification_status == "metadata_matched"
    assert result.verification_method == "doi"
    assert result.publication_year == 2024
    assert result.title_match_score == 1.0


def test_verify_source_using_title(monkeypatch):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://example.com/research",
    )

    fake_metadata = {
        "message": {
            "items": [
                {
                    "DOI": "10.1234/example.2024",
                    "title": [
                        "Artificial Intelligence in Healthcare"
                    ],
                    "container-title": ["Research Journal"],
                    "publisher": "Example Publisher",
                    "issued": {
                        "date-parts": [[2024]]
                    },
                }
            ]
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.verification_status == "metadata_matched"
    assert result.verification_method == "title"
    assert result.doi == "10.1234/example.2024"


def test_verify_source_not_found(monkeypatch):
    source = create_source(
        "Unknown Research Article",
        "https://example.com/article",
    )

    fake_metadata = {
        "message": {
            "items": []
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.verification_status == "not_found"


def test_doi_title_mismatch(monkeypatch):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://doi.org/10.1234/example.2024",
    )

    fake_metadata = {
        "message": {
            "DOI": "10.1234/example.2024",
            "title": ["Marine Biology Research"],
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.verification_status == "metadata_mismatch"


def test_verify_source_extracts_publication_authors(monkeypatch):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://doi.org/10.1234/example.2024",
    )

    fake_metadata = {
        "message": {
            "DOI": "10.1234/example.2024",
            "title": ["Artificial Intelligence in Healthcare"],
            "author": [
                {
                    "given": "John",
                    "family": "Smith",
                },
                {
                    "given": "Sarah",
                    "family": "Johnson",
                },
            ],
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert len(result.authors) == 2

    assert result.authors[0].given_name == "John"
    assert result.authors[0].family_name == "Smith"

    assert result.authors[1].given_name == "Sarah"
    assert result.authors[1].family_name == "Johnson"


def test_verify_source_extracts_publication_details(monkeypatch):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://doi.org/10.1234/example.2024",
    )

    fake_metadata = {
        "message": {
            "DOI": "10.1234/example.2024",
            "title": ["Artificial Intelligence in Healthcare"],
            "volume": "12",
            "issue": "3",
            "page": "120-135",
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.volume == "12"
    assert result.issue == "3"
    assert result.page == "120-135"


def test_verify_source_handles_missing_publication_metadata(
    monkeypatch,
):
    source = create_source(
        "Artificial Intelligence in Healthcare",
        "https://doi.org/10.1234/example.2024",
    )

    fake_metadata = {
        "message": {
            "DOI": "10.1234/example.2024",
            "title": ["Artificial Intelligence in Healthcare"],
        }
    }

    monkeypatch.setattr(
        "app.services.source_verifier.fetch_crossref_metadata",
        lambda endpoint, params=None: fake_metadata,
    )

    result = verify_source(source)

    assert result.authors == []
    assert result.volume is None
    assert result.issue is None
    assert result.page is None
