
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from app.schemas.research_result import ResearchResult
from app.schemas.synthesis import ResearchSynthesis
from app.services.research_pipeline import (
    research_and_synthesize,
    research_and_synthesize_with_sources,
    retrieve_and_rerank_chunks,
)


def make_retrieved_chunks():
    return [
        (
            Document(
                page_content="Exercise can improve mental health.",
                metadata={"source_url": "https://example.com/1"},
            ),
            0.25,
        ),
        (
            Document(
                page_content="Physical activity may reduce depression.",
                metadata={"source_url": "https://example.com/2"},
            ),
            0.30,
        ),
    ]


def test_pipeline_calls_retrieval_and_reranking():
    retrieved = make_retrieved_chunks()

    reranked = [
        (retrieved[1][0], 0.95),
        (retrieved[0][0], 0.80),
    ]

    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            return_value=retrieved,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.rerank_research_chunks",
            return_value=reranked,
        ) as mock_rerank,
    ):
        result = retrieve_and_rerank_chunks(
            query="Does exercise improve mental health?",
        )

    assert result == reranked

    mock_retrieve.assert_called_once_with(
        query="Does exercise improve mental health?",
        k=20,
        source_category=None,
        verification_status=None,
    )

    mock_rerank.assert_called_once_with(
        query="Does exercise improve mental health?",
        retrieved_chunks=retrieved,
        top_n=5,
    )


def test_pipeline_passes_metadata_filters():
    retrieved = make_retrieved_chunks()

    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            return_value=retrieved,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.rerank_research_chunks",
            return_value=retrieved[:1],
        ),
    ):
        retrieve_and_rerank_chunks(
            query="AI healthcare",
            source_category="academic_or_official_candidate",
            verification_status="metadata_matched",
        )

    mock_retrieve.assert_called_once_with(
        query="AI healthcare",
        k=20,
        source_category="academic_or_official_candidate",
        verification_status="metadata_matched",
    )


def test_pipeline_passes_custom_limits():
    retrieved = make_retrieved_chunks()

    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            return_value=retrieved,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.rerank_research_chunks",
            return_value=retrieved[:1],
        ) as mock_rerank,
    ):
        retrieve_and_rerank_chunks(
            query="AI healthcare",
            k=10,
            top_n=1,
        )

    assert mock_retrieve.call_args.kwargs["k"] == 10
    assert mock_rerank.call_args.kwargs["top_n"] == 1


def test_pipeline_returns_empty_when_no_chunks_found():
    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            return_value=[],
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.rerank_research_chunks",
            return_value=[],
        ) as mock_rerank,
    ):
        result = retrieve_and_rerank_chunks(
            query="AI healthcare",
        )

    assert result == []
    mock_retrieve.assert_called_once()
    mock_rerank.assert_called_once()


@pytest.mark.parametrize(
    "top_n",
    [0, -1, True, 1.5, "5", None],
)
def test_pipeline_rejects_invalid_top_n(top_n):
    with patch(
        "app.services.research_pipeline.retrieve_relevant_chunks"
    ) as mock_retrieve:

        with pytest.raises(
            ValueError,
            match="top_n must be a positive integer",
        ):
            retrieve_and_rerank_chunks(
                query="AI healthcare",
                top_n=top_n,
            )

    mock_retrieve.assert_not_called()

def test_research_and_synthesize_connects_pipeline():
    reranked = make_retrieved_chunks()

    expected_synthesis = ResearchSynthesis(
        main_answer="Exercise may improve mental health.",
        key_findings=[],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="medium",
        insufficient_evidence=False,
    )

    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=reranked,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=expected_synthesis,
        ) as mock_synthesize,
    ):
        result = research_and_synthesize(
            query="Does exercise improve mental health?",
        )

    assert result == expected_synthesis

    mock_retrieve.assert_called_once_with(
        query="Does exercise improve mental health?",
        k=20,
        top_n=5,
        source_category=None,
        verification_status=None,
    )

    mock_synthesize.assert_called_once_with(
        query="Does exercise improve mental health?",
        retrieved_chunks=reranked,
    )


def test_research_and_synthesize_passes_custom_filters():
    reranked = make_retrieved_chunks()

    expected_synthesis = ResearchSynthesis(
        main_answer="Research answer.",
        key_findings=[],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="low",
        insufficient_evidence=False,
    )

    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=reranked,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=expected_synthesis,
        ),
    ):
        result = research_and_synthesize(
            query="AI healthcare",
            k=10,
            top_n=3,
            source_category="research_candidate",
            verification_status="metadata_matched",
        )

    assert result == expected_synthesis

    mock_retrieve.assert_called_once_with(
        query="AI healthcare",
        k=10,
        top_n=3,
        source_category="research_candidate",
        verification_status="metadata_matched",
    )
def test_research_and_synthesize_with_sources_connects_pipeline():
    reranked = make_retrieved_chunks()

    expected_synthesis = ResearchSynthesis(
        main_answer="Research answer.",
        key_findings=[],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="medium",
        insufficient_evidence=False,
    )

    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=reranked,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=expected_synthesis,
        ) as mock_synthesize,
        patch(
            "app.services.research_pipeline.map_evidence_to_sources",
            return_value=[],
        ) as mock_mapper,
    ):
        result = research_and_synthesize_with_sources(
            query="AI healthcare",
        )

    assert isinstance(result, ResearchResult)
    assert result.synthesis == expected_synthesis
    assert result.evidence_mappings == []

    mock_retrieve.assert_called_once_with(
        query="AI healthcare",
        k=20,
        top_n=5,
        source_category=None,
        verification_status=None,
    )

    mock_synthesize.assert_called_once_with(
        query="AI healthcare",
        retrieved_chunks=reranked,
    )

    mock_mapper.assert_called_once_with(
        retrieved_chunks=reranked,
    )


def test_research_and_synthesize_with_sources_passes_custom_filters():
    reranked = make_retrieved_chunks()

    expected_synthesis = ResearchSynthesis(
        main_answer="Filtered research answer.",
        key_findings=[],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="low",
        insufficient_evidence=False,
    )

    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=reranked,
        ) as mock_retrieve,
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=expected_synthesis,
        ),
        patch(
            "app.services.research_pipeline.map_evidence_to_sources",
            return_value=[],
        ),
    ):
        result = research_and_synthesize_with_sources(
            query="AI healthcare",
            k=10,
            top_n=3,
            source_category="research_candidate",
            verification_status="metadata_matched",
        )

    assert result.synthesis == expected_synthesis

    mock_retrieve.assert_called_once_with(
        query="AI healthcare",
        k=10,
        top_n=3,
        source_category="research_candidate",
        verification_status="metadata_matched",
    )


def test_research_and_synthesize_with_sources_handles_no_evidence():
    expected_synthesis = ResearchSynthesis(
        main_answer="Insufficient evidence.",
        key_findings=[],
        evidence_conflicts=[],
        limitations=["No relevant evidence."],
        unanswered_questions=["AI healthcare"],
        overall_confidence="low",
        insufficient_evidence=True,
    )

    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=[],
        ),
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=expected_synthesis,
        ),
        patch(
            "app.services.research_pipeline.map_evidence_to_sources",
            return_value=[],
        ),
    ):
        result = research_and_synthesize_with_sources(
            query="AI healthcare",
        )

    assert result.synthesis.insufficient_evidence is True
    assert result.evidence_mappings == []


def test_pipeline_propagates_retrieval_failure():
    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            side_effect=RuntimeError("Retrieval failed"),
        ),
        patch(
            "app.services.research_pipeline.rerank_research_chunks"
        ) as mock_rerank,
    ):
        with pytest.raises(RuntimeError, match="Retrieval failed"):
            retrieve_and_rerank_chunks(query="AI healthcare")

    mock_rerank.assert_not_called()


def test_pipeline_propagates_reranking_failure():
    with (
        patch(
            "app.services.research_pipeline.retrieve_relevant_chunks",
            return_value=make_retrieved_chunks(),
        ),
        patch(
            "app.services.research_pipeline.rerank_research_chunks",
            side_effect=RuntimeError("Reranking failed"),
        ),
    ):
        with pytest.raises(RuntimeError, match="Reranking failed"):
            retrieve_and_rerank_chunks(query="AI healthcare")


def test_research_and_synthesize_propagates_synthesis_failure():
    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=make_retrieved_chunks(),
        ),
        patch(
            "app.services.research_pipeline.synthesize_research",
            side_effect=RuntimeError("Synthesis failed"),
        ),
    ):
        with pytest.raises(RuntimeError, match="Synthesis failed"):
            research_and_synthesize(query="AI healthcare")


def test_research_and_synthesize_with_sources_propagates_mapping_failure():
    with (
        patch(
            "app.services.research_pipeline.retrieve_and_rerank_chunks",
            return_value=make_retrieved_chunks(),
        ),
        patch(
            "app.services.research_pipeline.synthesize_research",
            return_value=ResearchSynthesis(
                main_answer="Research answer.",
                key_findings=[],
                evidence_conflicts=[],
                limitations=[],
                unanswered_questions=[],
                overall_confidence="medium",
                insufficient_evidence=False,
            ),
        ),
        patch(
            "app.services.research_pipeline.map_evidence_to_sources",
            side_effect=RuntimeError("Evidence mapping failed"),
        ),
    ):
        with pytest.raises(
            RuntimeError,
            match="Evidence mapping failed",
        ):
            research_and_synthesize_with_sources(
                query="AI healthcare"
            )
