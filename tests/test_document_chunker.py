
from app.schemas.content import RetrievedContent
from app.schemas.source import (
    ResearchSourceResult,
    SearchResult,
    SourceEvaluation,
    SourceVerification,
)
from app.services.document_chunker import chunk_research_source


def create_research_source(text: str) -> ResearchSourceResult:
    return ResearchSourceResult(
        search_query="Artificial Intelligence research",
        source=SearchResult(
            title="AI Research Paper",
            url="https://example.com/research",
            content="Research paper summary",
            score=0.95,
        ),
        evaluation=SourceEvaluation(
            title="AI Research Paper",
            domain="example.com",
            relevance_level="high",
            source_category="research_candidate",
            credibility_indicators=["Research publication"],
            verification_status="not_verified",
            requires_manual_verification=True,
        ),
        verification=SourceVerification(
            verification_status="metadata_matched",
            verification_method="crossref",
            doi="10.1234/example",
            matched_title="AI Research Paper",
            publication_name="Example Journal",
            publisher="Example Publisher",
            publication_year=2025,
            title_match_score=0.98,
                        authors=[
                {
                    "given_name": "John",
                    "family_name": "Smith",
                },
                {
                    "given_name": "Sarah",
                    "family_name": "Johnson",
                },
            ],
            volume="12",
            issue="3",
            page="120-135",
            verification_note="Metadata matched",
        ),
        retrieved_content=RetrievedContent(
            url="https://example.com/research",
            content_type="html",
            text=text,
            retrieval_status="success",
        ),
    )


def test_long_content_is_split_into_multiple_chunks():
    text = "Artificial intelligence research. " * 100

    chunks = chunk_research_source(create_research_source(text))

    assert len(chunks) > 1
    assert all(chunk.page_content for chunk in chunks)


def test_chunks_preserve_source_metadata():
    text = "Research content. " * 100

    chunks = chunk_research_source(create_research_source(text))

    assert chunks

    for chunk in chunks:
        assert chunk.metadata["title"] == "AI Research Paper"
        assert chunk.metadata["source_url"] == (
            "https://example.com/research"
        )
        assert chunk.metadata["doi"] == "10.1234/example"
        assert chunk.metadata["source_category"] == "research_candidate"


def test_chunks_have_unique_sequential_indexes():
    text = "Research content. " * 100

    chunks = chunk_research_source(create_research_source(text))

    indexes = [chunk.metadata["chunk_index"] for chunk in chunks]

    assert indexes == list(range(len(chunks)))


def test_missing_retrieved_content_returns_empty_list():
    source = create_research_source("Research content. " * 100)
    source.retrieved_content = None

    assert chunk_research_source(source) == []

def test_whitespace_only_content_returns_empty_list():
    source = create_research_source("Valid research content.")

    source.retrieved_content.text = "   \n  "

    assert chunk_research_source(source) == []


def test_chunks_do_not_exceed_configured_chunk_size():
    from app.services.document_chunker import CHUNK_SIZE

    text = "Artificial intelligence research. " * 200

    chunks = chunk_research_source(create_research_source(text))

    assert chunks
    assert all(
        len(chunk.page_content) <= CHUNK_SIZE
        for chunk in chunks
    )


def test_consecutive_chunks_have_expected_overlap():
    text = " ".join(
        f"researchword{i}" for i in range(500)
    )

    chunks = chunk_research_source(create_research_source(text))

    assert len(chunks) > 1

    first_words = set(chunks[0].page_content.split())
    second_words = set(chunks[1].page_content.split())

    shared_words = first_words.intersection(second_words)

    assert shared_words, "Consecutive chunks should share overlapping words"

def test_chunks_preserve_bibliographic_metadata():
    text = "Research content. " * 100

    chunks = chunk_research_source(
        create_research_source(text)
    )

    assert chunks

    for chunk in chunks:
        metadata = chunk.metadata

        assert metadata["publisher"] == "Example Publisher"

        assert metadata["authors"] == [
            {
                "given_name": "John",
                "family_name": "Smith",
            },
            {
                "given_name": "Sarah",
                "family_name": "Johnson",
            },
        ]

        assert metadata["volume"] == "12"
        assert metadata["issue"] == "3"
        assert metadata["page"] == "120-135"
