from unittest.mock import patch

import pytest

from app.schemas.research_graph_state import ResearchGraphState
from app.schemas.research import ResearchPlan
from app.services.research_graph_nodes import planning_node
from app.schemas.source import (
    SearchResult,
    SourceEvaluation,
    SourceVerification,
    ResearchSourceResult,
    RankedResearchSource,
)
from langchain_core.documents import Document


def test_planning_node_generates_research_plan():
    expected_plan = ResearchPlan(
        topic="AI in Healthcare",
        research_type="mixed_methods",
        topic_summary="A study of AI applications in healthcare.",
        research_objectives=[
            "Study AI applications",
            "Analyze benefits",
            "Identify limitations",
            "Evaluate challenges",
        ],
        research_questions=[
            "How is AI used in healthcare?",
            "What are its benefits?",
            "What challenges exist?",
        ],
        research_scope="General healthcare sector.",
        methodology="Mixed-methods research.",
        potential_challenges=[
            "Data privacy",
            "Implementation cost",
            "Data quality",
        ],
        keywords=[
            "AI",
            "Healthcare",
            "Machine Learning",
            "Medical Technology",
        ],
    )

    state: ResearchGraphState = {
        "research_topic": "AI in Healthcare"
    }

    with patch(
        "app.services.research_graph_nodes.generate_research_plan",
        return_value=expected_plan,
    ) as mock_planner:
        result = planning_node(state)

    mock_planner.assert_called_once_with(
        research_topic="AI in Healthcare"
    )

    assert result == {"research_plan": expected_plan}


@pytest.mark.parametrize(
    "topic",
    ["", "   ", None],
)
def test_planning_node_rejects_empty_topic(topic):
    state = {"research_topic": topic}

    with patch(
        "app.services.research_graph_nodes.generate_research_plan"
    ) as mock_planner:
        with pytest.raises(ValueError, match="Research topic cannot be empty"):
            planning_node(state)

    mock_planner.assert_not_called()
def test_discovery_node_returns_ranked_sources():
    from app.services.research_graph_nodes import discovery_node

    from app.schemas.research import ResearchPlan

    research_plan = ResearchPlan(
        topic="AI in Healthcare",
        research_type="mixed_methods",
        topic_summary="A study of AI applications in healthcare.",
        research_objectives=[
            "Study AI applications",
            "Analyze benefits",
            "Identify limitations",
            "Evaluate challenges",
        ],
        research_questions=[
            "How is AI used in healthcare?",
            "What are its benefits?",
            "What challenges exist?",
        ],
        research_scope="General healthcare sector.",
        methodology="Mixed-methods research.",
        potential_challenges=[
            "Data privacy",
            "Implementation cost",
            "Data quality",
        ],
        keywords=[
            "AI",
            "Healthcare",
            "Machine Learning",
            "Medical Technology",
        ],
    )

    state = {"research_plan": research_plan}

    expected_sources = []

    with patch(
        "app.services.research_graph_nodes.search_and_rank_research_plan",
        return_value=expected_sources,
    ) as mock_search:
        result = discovery_node(state)

    mock_search.assert_called_once_with(plan=research_plan)

    assert result == {"ranked_sources": expected_sources}


def test_discovery_node_rejects_missing_research_plan():
    from app.services.research_graph_nodes import discovery_node

    with patch(
        "app.services.research_graph_nodes.search_and_rank_research_plan"
    ) as mock_search:
        with pytest.raises(ValueError, match="Research plan is required"):
            discovery_node({})

    mock_search.assert_not_called()


def test_synthesis_node_returns_research_synthesis():
    from app.services.research_graph_nodes import synthesis_node

    expected_synthesis = object()
    retrieved_chunks = [("document-1", 0.95)]

    state = {
        "research_topic": "AI in Healthcare",
        "retrieved_chunks": retrieved_chunks,
    }

    with patch(
        "app.services.research_graph_nodes.synthesize_research",
        return_value=expected_synthesis,
    ) as mock_synthesizer:
        result = synthesis_node(state)

    mock_synthesizer.assert_called_once_with(
        query="AI in Healthcare",
        retrieved_chunks=retrieved_chunks,
    )

    assert result == {
        "research_synthesis": expected_synthesis
    }


def test_synthesis_node_handles_missing_retrieved_chunks():
    from app.services.research_graph_nodes import synthesis_node

    expected_synthesis = object()

    with patch(
        "app.services.research_graph_nodes.synthesize_research",
        return_value=expected_synthesis,
    ) as mock_synthesizer:
        result = synthesis_node({
            "research_topic": "AI in Healthcare"
        })

    mock_synthesizer.assert_called_once_with(
        query="AI in Healthcare",
        retrieved_chunks=[],
    )

    assert result == {
        "research_synthesis": expected_synthesis
    }


@pytest.mark.parametrize(
    "topic",
    ["", "   ", None],
)
def test_synthesis_node_rejects_empty_topic(topic):
    from app.services.research_graph_nodes import synthesis_node

    with patch(
        "app.services.research_graph_nodes.synthesize_research"
    ) as mock_synthesizer:
        with pytest.raises(
            ValueError,
            match="Research topic cannot be empty",
        ):
            synthesis_node({
                "research_topic": topic,
                "retrieved_chunks": [],
            })

    mock_synthesizer.assert_not_called()

from unittest.mock import MagicMock


def test_citation_node_generates_and_verifies_citations():
    from app.services.research_graph_nodes import citation_node

    synthesis = object()
    mapping = MagicMock()
    enriched_mapping = MagicMock()
    verification = object()
    expected_result = object()

    mapping.citation = object()
    mapping.model_copy.return_value = enriched_mapping

    retrieved_chunks = [("document-1", 0.95)]

    with (
        patch(
            "app.services.research_graph_nodes.map_evidence_to_sources",
            return_value=[mapping],
        ) as mock_mapper,
        patch(
            "app.services.research_graph_nodes.generate_apa_citation",
            return_value="APA 7 citation",
        ) as mock_generator,
        patch(
            "app.services.research_graph_nodes.verify_citation",
            return_value=verification,
        ) as mock_verifier,
        patch(
            "app.services.research_graph_nodes.ResearchResult",
            return_value=expected_result,
        ) as mock_result,
    ):
        result = citation_node({
            "research_synthesis": synthesis,
            "retrieved_chunks": retrieved_chunks,
        })

    mock_mapper.assert_called_once_with(retrieved_chunks)

    mock_generator.assert_called_once_with(mapping.citation)
    mock_verifier.assert_called_once_with(mapping.citation)

    mapping.model_copy.assert_called_once_with(
        update={
            "apa_citation": "APA 7 citation",
            "citation_verification": verification,
        }
    )

    mock_result.assert_called_once_with(
        synthesis=synthesis,
        evidence_mappings=[enriched_mapping],
    )

    assert result == {"research_result": expected_result}


def test_citation_node_handles_empty_evidence_mappings():
    from app.services.research_graph_nodes import citation_node

    synthesis = object()
    expected_result = object()

    with (
        patch(
            "app.services.research_graph_nodes.map_evidence_to_sources",
            return_value=[],
        ),
        patch(
            "app.services.research_graph_nodes.ResearchResult",
            return_value=expected_result,
        ) as mock_result,
    ):
        result = citation_node({
            "research_synthesis": synthesis,
            "retrieved_chunks": [],
        })

    mock_result.assert_called_once_with(
        synthesis=synthesis,
        evidence_mappings=[],
    )

    assert result == {"research_result": expected_result}


def test_citation_node_rejects_missing_synthesis():
    from app.services.research_graph_nodes import citation_node

    with (
        patch(
            "app.services.research_graph_nodes.map_evidence_to_sources"
        ) as mock_mapper,
        pytest.raises(
            ValueError,
            match="Research synthesis is required",
        ),
    ):
        citation_node({})

    mock_mapper.assert_not_called()

def create_ranked_source():
    research_source = ResearchSourceResult(
        search_query="AI in Healthcare",
        source=SearchResult(
            title="AI Healthcare Research",
            url="https://example.com/research",
            content="Research content.",
            score=0.9,
        ),
        evaluation=SourceEvaluation(
            title="AI Healthcare Research",
            domain="example.com",
            relevance_level="high",
            source_category="research_candidate",
            credibility_indicators=[],
            verification_status="not_verified",
            requires_manual_verification=True,
        ),
        verification=SourceVerification(
            verification_status="not_found",
            verification_method="crossref",
            verification_note="No matching metadata found.",
        ),
    )

    return RankedResearchSource(
        research_source=research_source,
        ranking_score=85,
        ranking_label="high_priority",
        ranking_breakdown={"relevance": 30.0},
        requires_manual_review=True,
    )


def test_storage_node_chunks_and_stores_ranked_sources():
    from app.services.research_graph_nodes import storage_node

    ranked_sources = [create_ranked_source(), create_ranked_source()]
    chunks = [Document(page_content="chunk 1"), Document(page_content="chunk 2")]

    with (
        patch(
            "app.services.research_graph_nodes.chunk_research_source",
            side_effect=[[chunks[0]], [chunks[1]]],
        ) as mock_chunker,
        patch(
            "app.services.research_graph_nodes.add_chunks_to_vector_store"
        ) as mock_store,
    ):
        result = storage_node({"ranked_sources": ranked_sources})

    assert result == {}
    assert mock_chunker.call_count == 2
    mock_store.assert_called_once_with(chunks)


def test_storage_node_skips_vector_store_when_no_chunks():
    from app.services.research_graph_nodes import storage_node

    with (
        patch(
            "app.services.research_graph_nodes.chunk_research_source",
            return_value=[],
        ),
        patch(
            "app.services.research_graph_nodes.add_chunks_to_vector_store"
        ) as mock_store,
    ):
        result = storage_node({
            "ranked_sources": [create_ranked_source()]
        })

    assert result == {}
    mock_store.assert_not_called()


def test_storage_node_rejects_missing_ranked_sources():
    from app.services.research_graph_nodes import storage_node

    with (
        patch(
            "app.services.research_graph_nodes.chunk_research_source"
        ) as mock_chunker,
        pytest.raises(ValueError, match="Ranked sources are required"),
    ):
        storage_node({})

    mock_chunker.assert_not_called()


def test_retrieval_node_returns_retrieved_chunks():
    from app.services.research_graph_nodes import retrieval_node

    expected_chunks = [
        (Document(page_content="Research evidence"), 0.95)
    ]

    with patch(
        "app.services.research_graph_nodes.retrieve_and_rerank_chunks",
        return_value=expected_chunks,
    ) as mock_retriever:
        result = retrieval_node({
            "research_topic": "AI in Healthcare"
        })

    mock_retriever.assert_called_once_with(
        query="AI in Healthcare"
    )
    assert result == {"retrieved_chunks": expected_chunks}


def test_retrieval_node_handles_empty_results():
    from app.services.research_graph_nodes import retrieval_node

    with patch(
        "app.services.research_graph_nodes.retrieve_and_rerank_chunks",
        return_value=[],
    ) as mock_retriever:
        result = retrieval_node({
            "research_topic": "AI in Healthcare"
        })

    mock_retriever.assert_called_once_with(
        query="AI in Healthcare"
    )
    assert result == {"retrieved_chunks": []}


@pytest.mark.parametrize("topic", ["", "   ", None])
def test_retrieval_node_rejects_empty_topic(topic):
    from app.services.research_graph_nodes import retrieval_node

    with (
        patch(
            "app.services.research_graph_nodes.retrieve_and_rerank_chunks"
        ) as mock_retriever,
        pytest.raises(
            ValueError,
            match="Research topic cannot be empty",
        ),
    ):
        retrieval_node({"research_topic": topic})

    mock_retriever.assert_not_called()
