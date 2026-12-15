
from typing import TypedDict

from langchain_core.documents import Document

from app.schemas.research import ResearchPlan
from app.schemas.source import RankedResearchSource
from app.schemas.synthesis import ResearchSynthesis
from app.schemas.research_result import ResearchResult


class ResearchGraphState(TypedDict, total=False):
    """
    Shared state for the LangGraph research workflow.
    """

    research_topic: str
    research_plan: ResearchPlan
    ranked_sources: list[RankedResearchSource]
    retrieved_chunks: list[tuple[Document, float]]
    research_synthesis: ResearchSynthesis
    research_result: ResearchResult
