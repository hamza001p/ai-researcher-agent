
import pytest
from langchain_core.documents import Document

from app.schemas.evidence_mapping import EvidenceSourceMapping
from app.services.evidence_mapper import map_evidence_to_sources
from app.services.vector_store import _generate_chunk_ids


def create_retrieved_chunk(metadata=None):
    document = Document(
        page_content="Research evidence content.",
        metadata=metadata or {
            "title": "AI Research",
            "source_url": "https://example.com/research",
        },
    )

    return document, 0.95


def test_maps_evidence_to_original_source():
    retrieved_chunks = [
        create_retrieved_chunk()
    ]

    mappings = map_evidence_to_sources(retrieved_chunks)

    assert len(mappings) == 1
    assert isinstance(mappings[0], EvidenceSourceMapping)
    assert mappings[0].source_title == "AI Research"
    assert mappings[0].source_url == (
        "https://example.com/research"
    )


def test_mapping_reuses_deterministic_evidence_ids():
    retrieved_chunks = [
        create_retrieved_chunk()
    ]

    mappings = map_evidence_to_sources(retrieved_chunks)

    expected_ids = _generate_chunk_ids(
        [retrieved_chunks[0][0]]
    )

    assert mappings[0].evidence_id == expected_ids[0]


def test_mapping_preserves_bibliographic_metadata():
    retrieved_chunks = [
        create_retrieved_chunk({
            "title": "AI Research",
            "source_url": "https://example.com/research",
            "doi": "10.1234/example",
            "publication_name": "Research Journal",
            "publication_year": 2025,
            "publisher": "Example Publisher",
            "authors": [
                {
                    "given_name": "John",
                    "family_name": "Smith",
                }
            ],
            "volume": "12",
            "issue": "3",
            "page": "120-135",
        })
    ]

    mappings = map_evidence_to_sources(retrieved_chunks)

    citation = mappings[0].citation

    assert citation.article_title == "AI Research"
    assert citation.doi == "10.1234/example"
    assert citation.publication_name == "Research Journal"
    assert citation.publication_year == 2025
    assert citation.publisher == "Example Publisher"
    assert citation.authors[0].family_name == "Smith"
    assert citation.volume == "12"
    assert citation.issue == "3"
    assert citation.page == "120-135"
    assert citation.url == "https://example.com/research"


def test_mapping_handles_missing_optional_metadata():
    mappings = map_evidence_to_sources([
        create_retrieved_chunk()
    ])

    citation = mappings[0].citation

    assert citation.authors == []
    assert citation.publication_year is None
    assert citation.doi is None
    assert citation.publication_name is None


def test_mapping_rejects_missing_source_title():
    retrieved_chunks = [
        create_retrieved_chunk({
            "source_url": "https://example.com/research",
        })
    ]

    with pytest.raises(ValueError, match="title and source URL"):
        map_evidence_to_sources(retrieved_chunks)


def test_mapping_rejects_missing_source_url():
    retrieved_chunks = [
        create_retrieved_chunk({
            "title": "AI Research",
        })
    ]

    with pytest.raises(ValueError, match="title and source URL"):
        map_evidence_to_sources(retrieved_chunks)


def test_mapping_returns_empty_list_for_no_chunks():
    assert map_evidence_to_sources([]) == []


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        "invalid",
        [("not a document", 0.95)],
        [(Document(page_content="test"),)],
    ],
)
def test_mapping_rejects_invalid_input(invalid_input):
    with pytest.raises(ValueError):
        map_evidence_to_sources(invalid_input)
