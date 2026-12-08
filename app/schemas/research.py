
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ResearchType(str, Enum):
    QUALITATIVE = "qualitative"
    QUANTITATIVE = "quantitative"
    MIXED_METHODS = "mixed_methods"


class ResearchPlan(BaseModel):
    """
    Structured output for a research plan.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    topic: str = Field(
        ...,
        min_length=1,
        description="The original research topic."
    )

    research_type: ResearchType = Field(
        description="The selected research methodology type."
    )

    topic_summary: str = Field(
        description="A concise explanation of the research topic."
    )

    research_objectives: list[str] = Field(
        min_length=4,
        max_length=6,
        description="Four to six research objectives."
    )

    research_questions: list[str] = Field(
        min_length=3,
        max_length=5,
        description="Three to five important research questions."
    )

    research_scope: str = Field(
        description="The boundaries and coverage of the research."
    )

    methodology: str = Field(
        description="The recommended research methodology."
    )

    potential_challenges: list[str] = Field(
        min_length=3,
        max_length=5,
        description="Three to five potential research challenges."
    )

    keywords: list[str] = Field(
        min_length=4,
        max_length=8,
        description="Four to eight relevant research keywords."
    )
