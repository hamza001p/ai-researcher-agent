
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.services import research_reranker


def make_chunks():
    return [
        (
            Document(
                page_content="Exercise may improve mental health.",
                metadata={"source_url": "https://example.com/1"},
            ),
            0.25,
        ),
        (
            Document(
                page_content="Computer processors have multiple cores.",
                metadata={"source_url": "https://example.com/2"},
            ),
            0.30,
        ),
        (
            Document(
                page_content="Physical activity can reduce depression symptoms.",
                metadata={"source_url": "https://example.com/3"},
            ),
            0.20,
        ),
    ]


def test_rerank_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty"):
        research_reranker.rerank_research_chunks("  ", [])


@pytest.mark.parametrize("query", [None, 123, [], {}])
def test_rerank_rejects_non_string_query(query):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        research_reranker.rerank_research_chunks(query, [])


def test_rerank_rejects_non_list_chunks():
    with pytest.raises(ValueError, match="must be a list"):
        research_reranker.rerank_research_chunks(
            "mental health",
            "not a list",
        )


@pytest.mark.parametrize(
    "invalid_item",
    [
        "invalid",
        (Document(page_content="Text"),),
        (Document(page_content="Text"), 0.2, "extra"),
        ("not a document", 0.2),
        (None, 0.2),
        [Document(page_content="Text"), 0.2],
    ],
)
def test_rerank_rejects_invalid_chunk_items(invalid_item):
    with pytest.raises(ValueError, match="Each result"):
        research_reranker.rerank_research_chunks(
            "mental health",
            [invalid_item],
        )


@pytest.mark.parametrize("top_n", [0, -1, True, 1.5, "5", None])
def test_rerank_rejects_invalid_top_n(top_n):
    with pytest.raises(ValueError, match="positive integer"):
        research_reranker.rerank_research_chunks(
            "mental health",
            [],
            top_n=top_n,
        )


def test_rerank_returns_empty_list_without_loading_model(monkeypatch):
    def unexpected_model_load():
        raise AssertionError("Model should not load for empty results")

    monkeypatch.setattr(
        research_reranker,
        "get_reranker",
        unexpected_model_load,
    )

    result = research_reranker.rerank_research_chunks(
        "mental health",
        [],
    )

    assert result == []


def test_rerank_sorts_by_highest_score(monkeypatch):
    chunks = make_chunks()

    fake_model = Mock()
    fake_model.predict.return_value = [0.2, 0.95, 0.7]

    monkeypatch.setattr(
        research_reranker,
        "get_reranker",
        lambda: fake_model,
    )

    result = research_reranker.rerank_research_chunks(
        "Does exercise improve mental health?",
        chunks,
    )

    assert [score for _, score in result] == [0.95, 0.7, 0.2]


def test_rerank_returns_only_top_n_results(monkeypatch):
    chunks = make_chunks()

    fake_model = Mock()
    fake_model.predict.return_value = [0.2, 0.95, 0.7]

    monkeypatch.setattr(
        research_reranker,
        "get_reranker",
        lambda: fake_model,
    )

    result = research_reranker.rerank_research_chunks(
        "Does exercise improve mental health?",
        chunks,
        top_n=2,
    )

    assert len(result) == 2
    assert [score for _, score in result] == [0.95, 0.7]


def test_rerank_preserves_documents_and_metadata(monkeypatch):
    chunks = make_chunks()

    fake_model = Mock()
    fake_model.predict.return_value = [0.2, 0.95, 0.7]

    monkeypatch.setattr(
        research_reranker,
        "get_reranker",
        lambda: fake_model,
    )

    result = research_reranker.rerank_research_chunks(
        "mental health",
        chunks,
    )

    best_document = result[0][0]

    assert best_document is chunks[1][0]
    assert best_document.metadata["source_url"] == "https://example.com/2"


def test_rerank_strips_query_whitespace(monkeypatch):
    chunks = make_chunks()

    fake_model = Mock()
    fake_model.predict.return_value = [0.2, 0.95, 0.7]

    monkeypatch.setattr(
        research_reranker,
        "get_reranker",
        lambda: fake_model,
    )

    research_reranker.rerank_research_chunks(
        "  mental health  ",
        chunks,
    )

    pairs = fake_model.predict.call_args.args[0]

    assert all(query == "mental health" for query, _ in pairs)


def test_reranker_model_is_cached(monkeypatch):
    research_reranker.get_reranker.cache_clear()

    fake_model = Mock()
    constructor = Mock(return_value=fake_model)

    monkeypatch.setattr(
        research_reranker,
        "CrossEncoder",
        constructor,
    )

    monkeypatch.setenv(
        "CROSS_ENCODER_MODEL",
        "test-reranker-model",
    )

    try:
        first = research_reranker.get_reranker()
        second = research_reranker.get_reranker()

        assert first is second
        constructor.assert_called_once_with("test-reranker-model")

    finally:
        research_reranker.get_reranker.cache_clear()

def test_real_cross_encoder_reranks_relevant_research_chunks():
    research_reranker.get_reranker.cache_clear()

    chunks = [
        (
            Document(
                page_content=(
                    "A clinical study found that regular physical "
                    "exercise can reduce depressive symptoms and "
                    "improve mental wellbeing."
                ),
                metadata={"source_url": "https://example.com/exercise"},
            ),
            0.25,
        ),
        (
            Document(
                page_content=(
                    "Computer processors use multiple cores to "
                    "execute instructions efficiently."
                ),
                metadata={"source_url": "https://example.com/computers"},
            ),
            0.20,
        ),
        (
            Document(
                page_content=(
                    "Physical activity interventions were associated "
                    "with improvements in anxiety and depression."
                ),
                metadata={"source_url": "https://example.com/activity"},
            ),
            0.30,
        ),
    ]

    try:
        results = research_reranker.rerank_research_chunks(
            query="Does physical exercise improve mental health?",
            retrieved_chunks=chunks,
            top_n=2,
        )

        assert len(results) == 2

        returned_urls = [
            document.metadata["source_url"]
            for document, score in results
        ]

        assert "https://example.com/exercise" in returned_urls
        assert "https://example.com/activity" in returned_urls

        scores = [score for document, score in results]

        assert scores == sorted(scores, reverse=True)

    finally:
        research_reranker.get_reranker.cache_clear()
