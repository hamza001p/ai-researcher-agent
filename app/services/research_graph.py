
from langgraph.graph import END, START, StateGraph

from app.schemas.research_graph_state import ResearchGraphState
from app.services.research_graph_nodes import (
    planning_node,
    discovery_node,
    storage_node,
    retrieval_node,
    synthesis_node,
    citation_node,
)


def build_research_graph():
    """Build and compile the LangGraph research workflow."""

    builder = StateGraph(ResearchGraphState)

    builder.add_node("planning", planning_node)
    builder.add_node("discovery", discovery_node)
    builder.add_node("storage", storage_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("synthesis", synthesis_node)
    builder.add_node("citations", citation_node)

    builder.add_edge(START, "planning")
    builder.add_edge("planning", "discovery")
    builder.add_edge("discovery", "storage")
    builder.add_edge("storage", "retrieval")
    builder.add_edge("retrieval", "synthesis")
    builder.add_edge("synthesis", "citations")
    builder.add_edge("citations", END)

    return builder.compile()
