
import pytest
from pydantic import ValidationError

from app.schemas.research import ResearchPlan, ResearchType


def create_valid_research_plan():
    """Create valid test data without calling an LLM."""

    return {
        "topic": "Artificial Intelligence in Healthcare",
        "research_type": "mixed_methods",
        "topic_summary": "A study of AI applications in healthcare.",
        "research_objectives": [
            "Study AI applications",
            "Analyze benefits",
            "Identify limitations",
            "Evaluate challenges",
        ],
        "research_questions": [
            "How is AI used in healthcare?",
            "What are its benefits?",
            "What challenges exist?",
        ],
        "research_scope": "General healthcare sector.",
        "methodology": "Mixed-methods research.",
        "potential_challenges": [
            "Data privacy",
            "Implementation cost",
            "Data quality",
        ],
        "keywords": [
            "AI",
            "Healthcare",
            "Machine Learning",
            "Medical Technology",
        ],
    }


def test_valid_research_plan():
    plan = ResearchPlan(**create_valid_research_plan())

    assert isinstance(plan, ResearchPlan)


def test_research_type_is_enum():
    plan = ResearchPlan(**create_valid_research_plan())

    assert plan.research_type == ResearchType.MIXED_METHODS


def test_invalid_research_type():
    data = create_valid_research_plan()
    data["research_type"] = "experimental"

    with pytest.raises(ValidationError):
        ResearchPlan(**data)


def test_minimum_objectives_validation():
    data = create_valid_research_plan()
    data["research_objectives"] = [
        "Objective 1",
        "Objective 2",
        "Objective 3",
    ]

    with pytest.raises(ValidationError):
        ResearchPlan(**data)


def test_maximum_objectives_validation():
    data = create_valid_research_plan()
    data["research_objectives"].append("Objective 5")
    data["research_objectives"].append("Objective 6")
    data["research_objectives"].append("Objective 7")

    with pytest.raises(ValidationError):
        ResearchPlan(**data)


def test_empty_topic_validation():
    data = create_valid_research_plan()
    data["topic"] = "   "

    with pytest.raises(ValidationError):
        ResearchPlan(**data)


def test_topic_whitespace_is_stripped():
    data = create_valid_research_plan()
    data["topic"] = "  AI in Healthcare  "

    plan = ResearchPlan(**data)

    assert plan.topic == "AI in Healthcare"


def test_missing_required_field():
    data = create_valid_research_plan()
    del data["methodology"]

    with pytest.raises(ValidationError):
        ResearchPlan(**data)
def test_extra_field_is_rejected():
    data = create_valid_research_plan()
    data["unexpected_field"] = "This should not be allowed"

    with pytest.raises(ValidationError):
        ResearchPlan(**data)