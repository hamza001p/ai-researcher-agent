
from unittest.mock import patch
from langchain_chroma import Chroma

from app.embeddings import get_embeddings

import pytest
from langchain_core.documents import Document

from app.services.research_retriever import (
    retrieve_relevant_chunks,
)


def test_retrieval_uses_default_top_k():
    expected_results = [
        (
            Document(page_content="AI healthcare research."),
            0.25,
        )
    ]

    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        mock_store = mock_get_store.return_value
        mock_store.similarity_search_with_score.return_value = (
            expected_results
        )

        results = retrieve_relevant_chunks(
            "AI in healthcare"
        )

    assert results == expected_results

    mock_store.similarity_search_with_score.assert_called_once_with(
        query="AI in healthcare",
        k=5,
        filter=None,
    )


def test_retrieval_strips_query_whitespace():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        retrieve_relevant_chunks("  AI research  ")

        mock_get_store.return_value.similarity_search_with_score.assert_called_once_with(
            query="AI research",
            k=5,
            filter=None,
        )


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_retrieval_rejects_invalid_query(query):
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        with pytest.raises(ValueError, match="Query cannot be empty"):
            retrieve_relevant_chunks(query)

    mock_get_store.assert_not_called()


@pytest.mark.parametrize(
    "k",
    [
        0,
        -1,
        21,
        1.5,
        "5",
        True,
    ],
)
def test_retrieval_rejects_invalid_top_k(k):
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        with pytest.raises(
            ValueError,
            match="k must be an integer between 1 and 20",
        ):
            retrieve_relevant_chunks(
                query="AI research",
                k=k,
            )

    mock_get_store.assert_not_called()


def test_retrieval_accepts_maximum_top_k():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        retrieve_relevant_chunks(
            query="AI research",
            k=20,
        )

        mock_get_store.return_value.similarity_search_with_score.assert_called_once_with(
            query="AI research",
            k=20,
            filter=None,
        )


def test_retrieval_rejects_invalid_source_category():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        with pytest.raises(
            ValueError,
            match="Invalid source category",
        ):
            retrieve_relevant_chunks(
                query="AI research",
                source_category="unknown",
            )

    mock_get_store.assert_not_called()


def test_retrieval_rejects_invalid_verification_status():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        with pytest.raises(
            ValueError,
            match="Invalid verification status",
        ):
            retrieve_relevant_chunks(
                query="AI research",
                verification_status="verified",
            )

    mock_get_store.assert_not_called()


def test_retrieval_filters_by_source_category():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        retrieve_relevant_chunks(
            query="AI research",
            source_category="academic_or_official_candidate",
        )

        mock_get_store.return_value.similarity_search_with_score.assert_called_once_with(
            query="AI research",
            k=5,
            filter={
                "source_category": "academic_or_official_candidate"
            },
        )


def test_retrieval_filters_by_verification_status():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        retrieve_relevant_chunks(
            query="AI research",
            verification_status="metadata_matched",
        )

        mock_get_store.return_value.similarity_search_with_score.assert_called_once_with(
            query="AI research",
            k=5,
            filter={
                "verification_status": "metadata_matched"
            },
        )


def test_retrieval_combines_both_metadata_filters():
    with patch(
        "app.services.research_retriever.get_vector_store"
    ) as mock_get_store:

        retrieve_relevant_chunks(
            query="AI research",
            source_category="research_candidate",
            verification_status="metadata_matched",
        )

        mock_get_store.return_value.similarity_search_with_score.assert_called_once_with(
            query="AI research",
            k=5,
            filter={
                "$and": [
                    {"source_category": "research_candidate"},
                    {"verification_status": "metadata_matched"},
                ]
            },
        )

def test_real_semantic_retrieval_returns_relevant_chunk(
    tmp_path,
    monkeypatch,
):
    embeddings = get_embeddings()

    test_store = Chroma(
        collection_name="test_semantic_retrieval",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "semantic_test"),
    )

    monkeypatch.setattr(
        "app.services.research_retriever.get_vector_store",
        lambda: test_store,
    )

    documents = [
        Document(
            page_content=(
                "Machine learning models help doctors "
                "detect diseases and support clinical diagnosis."
            ),
            metadata={
                "source_url": "https://example.com/health",
                "source_category": "academic_or_official_candidate",
                "verification_status": "metadata_matched",
            },
        ),
        Document(
            page_content=(
                "Climate change affects global temperatures "
                "and environmental sustainability."
            ),
            metadata={
                "source_url": "https://example.com/climate",
                "source_category": "general_web",
                "verification_status": "not_found",
            },
        ),
    ]

    test_store.add_documents(
        documents=documents,
        ids=["health-1", "climate-1"],
    )

    results = retrieve_relevant_chunks(
        query="How can AI help doctors diagnose diseases?",
        k=1,
    )

    assert len(results) == 1

    retrieved_document, distance = results[0]

    assert retrieved_document.metadata["source_url"] == (
        "https://example.com/health"
    )
    assert "clinical diagnosis" in retrieved_document.page_content
    assert isinstance(distance, float)


def test_real_retrieval_applies_combined_metadata_filters(
    tmp_path,
    monkeypatch,
):
    embeddings = get_embeddings()

    test_store = Chroma(
        collection_name="test_retrieval_filters",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "filter_test"),
    )

    monkeypatch.setattr(
        "app.services.research_retriever.get_vector_store",
        lambda: test_store,
    )

    documents = [
        Document(
            page_content="AI and machine learning in medical research.",
            metadata={
                "source_url": "https://example.com/academic",
                "source_category": "academic_or_official_candidate",
                "verification_status": "metadata_matched",
            },
        ),
        Document(
            page_content="AI and machine learning in medical research.",
            metadata={
                "source_url": "https://example.com/unverified",
                "source_category": "academic_or_official_candidate",
                "verification_status": "not_found",
            },
        ),
        Document(
            page_content="AI and machine learning in medical research.",
            metadata={
                "source_url": "https://example.com/general",
                "source_category": "general_web",
                "verification_status": "metadata_matched",
            },
        ),
    ]

    test_store.add_documents(
        documents=documents,
        ids=["academic-1", "academic-2", "general-1"],
    )

    results = retrieve_relevant_chunks(
        query="Artificial intelligence in healthcare research",
        k=5,
        source_category="academic_or_official_candidate",
        verification_status="metadata_matched",
    )

    assert len(results) == 1

    retrieved_document, distance = results[0]

    assert retrieved_document.metadata["source_url"] == (
        "https://example.com/academic"
    )
    assert (
        retrieved_document.metadata["source_category"]
        == "academic_or_official_candidate"
    )
    assert (
        retrieved_document.metadata["verification_status"]
        == "metadata_matched"
    )
