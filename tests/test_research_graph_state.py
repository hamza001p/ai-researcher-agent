from typing import get_type_hints

from app.schemas.research_graph_state import ResearchGraphState


def test_research_graph_state_is_partial():
    assert ResearchGraphState.__total__ is False


def test_research_graph_state_has_expected_fields():
    expected_fields = {
        "research_topic",
        "research_plan",
        "ranked_sources",
        "retrieved_chunks",
        "research_synthesis",
        "research_result",
    }

    actual_fields = set(get_type_hints(ResearchGraphState))

    assert actual_fields == expected_fields


def test_research_graph_state_accepts_partial_state():
    state: ResearchGraphState = {
        "research_topic": "AI in Healthcare"
    }

    assert state["research_topic"] == "AI in Healthcare"
