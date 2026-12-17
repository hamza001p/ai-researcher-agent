
from contextlib import ExitStack
from unittest.mock import patch

import pytest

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


@pytest.mark.parametrize(
    "failed_node",
    [
        "planning",
        "discovery",
        "storage",
        "retrieval",
        "synthesis",
        "citations",
    ],
)
def test_research_graph_propagates_node_failure_and_stops_execution(
    failed_node,
):
    node_names = [
        "planning",
        "discovery",
        "storage",
        "retrieval",
        "synthesis",
        "citations",
    ]

    node_functions = {
        "planning": "planning_node",
        "discovery": "discovery_node",
        "storage": "storage_node",
        "retrieval": "retrieval_node",
        "synthesis": "synthesis_node",
        "citations": "citation_node",
    }

    execution_order = []

    def create_mock_node(node_name):
        def mock_node(state):
            execution_order.append(node_name)

            if node_name == failed_node:
                raise RuntimeError(
                    f"{node_name} node failed"
                )

            return {}

        return mock_node

    with ExitStack() as stack:
        for node_name, function_name in node_functions.items():
            stack.enter_context(
                patch(
                    f"app.services.research_graph.{function_name}",
                    side_effect=create_mock_node(node_name),
                )
            )

        graph = build_research_graph()

        with pytest.raises(
            RuntimeError,
            match=f"{failed_node} node failed",
        ):
            graph.invoke({
                "research_topic": "AI in Healthcare"
            })

    failed_index = node_names.index(failed_node)

    assert execution_order == node_names[:failed_index + 1]
