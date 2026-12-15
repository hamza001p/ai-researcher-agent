
from app.services.research_graph import build_research_graph


def test_research_graph_compiles():
    graph = build_research_graph()

    assert graph is not None


def test_research_graph_contains_all_nodes():
    graph = build_research_graph()

    expected_nodes = {
        "planning",
        "discovery",
        "storage",
        "retrieval",
        "synthesis",
        "citations",
    }

    actual_nodes = set(graph.get_graph().nodes)

    assert expected_nodes.issubset(actual_nodes)

from unittest.mock import patch


def test_research_graph_executes_complete_workflow():
    execution_order = []
    expected_result = object()

    def mock_planning(state):
        execution_order.append("planning")
        return {"research_plan": object()}

    def mock_discovery(state):
        execution_order.append("discovery")
        return {"ranked_sources": []}

    def mock_storage(state):
        execution_order.append("storage")
        return {}

    def mock_retrieval(state):
        execution_order.append("retrieval")
        return {"retrieved_chunks": []}

    def mock_synthesis(state):
        execution_order.append("synthesis")
        return {"research_synthesis": object()}

    def mock_citations(state):
        execution_order.append("citations")
        return {"research_result": expected_result}

    with (
        patch("app.services.research_graph.planning_node", mock_planning),
        patch("app.services.research_graph.discovery_node", mock_discovery),
        patch("app.services.research_graph.storage_node", mock_storage),
        patch("app.services.research_graph.retrieval_node", mock_retrieval),
        patch("app.services.research_graph.synthesis_node", mock_synthesis),
        patch("app.services.research_graph.citation_node", mock_citations),
    ):
        graph = build_research_graph()

        result = graph.invoke({
            "research_topic": "AI in Healthcare"
        })

    assert execution_order == [
        "planning",
        "discovery",
        "storage",
        "retrieval",
        "synthesis",
        "citations",
    ]

    assert result["research_result"] is expected_result
