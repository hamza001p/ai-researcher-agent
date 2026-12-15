
from langchain_core.documents import Document

from app.schemas.research_result import ResearchResult
from app.schemas.synthesis import ResearchSynthesis
from app.services.evidence_mapper import map_evidence_to_sources
from app.services.research_retriever import retrieve_relevant_chunks
from app.services.research_reranker import rerank_research_chunks
from app.services.research_synthesizer import synthesize_research

def retrieve_and_rerank_chunks(
    query: str,
    k: int = 20,
    top_n: int = 5,
    source_category: str | None = None,
    verification_status: str | None = None,
) -> list[tuple[Document, float]]:
    """
    Retrieve candidate research chunks and rerank them.

    Args:
        query: Research question.
        k: Number of candidates to retrieve from ChromaDB.
        top_n: Number of final reranked chunks to return.
        source_category: Optional source category filter.
        verification_status: Optional verification status filter.

    Returns:
        Documents sorted by Cross-Encoder relevance score,
        in descending order.
    """

    # Step 1: Validate final result limit before retrieval.
    if (
        isinstance(top_n, bool)
        or not isinstance(top_n, int)
        or top_n < 1
    ):
        raise ValueError("top_n must be a positive integer.")

    # Step 2: Retrieve semantic candidates.
    retrieved_chunks = retrieve_relevant_chunks(
        query=query,
        k=k,
        source_category=source_category,
        verification_status=verification_status,
    )

    # Step 3: Rerank retrieved candidates.
    reranked_chunks = rerank_research_chunks(
        query=query,
        retrieved_chunks=retrieved_chunks,
        top_n=top_n,
    )

    return reranked_chunks

def research_and_synthesize(
    query: str,
    k: int = 20,
    top_n: int = 5,
    source_category: str | None = None,
    verification_status: str | None = None,
) -> ResearchSynthesis:
    """
    Retrieve, rerank, and synthesize research evidence.
    """

    reranked_chunks = retrieve_and_rerank_chunks(
        query=query,
        k=k,
        top_n=top_n,
        source_category=source_category,
        verification_status=verification_status,
    )

    return synthesize_research(
        query=query,
        retrieved_chunks=reranked_chunks,
    )

def research_and_synthesize_with_sources(
    query: str,
    k: int = 20,
    top_n: int = 5,
    source_category: str | None = None,
    verification_status: str | None = None,
) -> ResearchResult:
    """
    Retrieve, rerank, synthesize, and map research evidence to sources.
    """

    reranked_chunks = retrieve_and_rerank_chunks(
        query=query,
        k=k,
        top_n=top_n,
        source_category=source_category,
        verification_status=verification_status,
    )

    synthesis = synthesize_research(
        query=query,
        retrieved_chunks=reranked_chunks,
    )

    evidence_mappings = map_evidence_to_sources(
        retrieved_chunks=reranked_chunks,
    )

    return ResearchResult(
        synthesis=synthesis,
        evidence_mappings=evidence_mappings,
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

    expected_mappings = []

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
            return_value=expected_mappings,
        ) as mock_mapper,
    ):
        result = research_and_synthesize_with_sources(
            query="AI healthcare",
        )

    assert isinstance(result, ResearchResult)
    assert result.synthesis == expected_synthesis
    assert result.evidence_mappings == expected_mappings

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
