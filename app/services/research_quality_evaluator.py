
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.llm import get_llm
from app.schemas.source import ResearchSourceResult
from app.schemas.research_quality import ResearchQualityAssessment


MIN_CONTENT_LENGTH = 1200

RESEARCH_EVIDENCE_INDICATORS = (
    "methodology",
    "research design",
    "participants",
    "sample size",
    "data collection",
    "data analysis",
    "findings",
    "results",
    "limitations",
    "survey",
    "interviews",
    "experiment",
    "randomized",
    "cohort",
    "regression",
)


parser = PydanticOutputParser(
    pydantic_object=ResearchQualityAssessment
)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an academic research quality evaluator.

            Your responsibility is to assess research quality using
            only the information explicitly available in the supplied
            research content.

            Evaluate these dimensions:

            1. Methodology quality.
            2. Evidence quality.
            3. Research design.
            4. Research limitations.
            5. Overall research quality.
            6. Confidence in the assessment.

            IMPORTANT RULES:

            - Never invent research methods, sample sizes, findings,
              statistics, participants, or limitations.
            - Do not assume a study is peer-reviewed merely because
              it has a DOI or appears on an academic website.
            - Do not treat publication metadata as proof of
              scientific validity.
            - If the supplied content does not provide enough
              information to assess a dimension, use
              insufficient_evidence for that dimension.
            - Do not classify missing information as weak research.
            - Distinguish between an actual research weakness and
              information that is simply unavailable.
            - Explain the reasons behind your assessment.
            - Always require manual review because this is an
              AI-generated preliminary scientific assessment.
            - If evidence is insufficient, overall_quality must be
              insufficient_evidence and confidence_level must be
              not_assessed.
            - If the assessment is completed, choose strong,
              moderate, or weak based on the available evidence.

            Return only the requested structured assessment.

            {format_instructions}
            """,
        ),
        (
            "human",
            """
            Assess the following research source.

            Title:
            {title}

            URL:
            {url}

            Available research content:
            {content}
            """,
        ),
    ]
)


def has_sufficient_research_content(content: str) -> bool:
    """
    Preliminary content sufficiency check.

    This is a screening heuristic, not proof that a complete
    research paper or scientific evidence is available.
    """

    if not content or len(content.strip()) < MIN_CONTENT_LENGTH:
        return False

    normalized_content = content.lower()

    matched_indicators = [
        indicator
        for indicator in RESEARCH_EVIDENCE_INDICATORS
        if indicator in normalized_content
    ]

    return len(matched_indicators) >= 3


def build_insufficient_evidence_result(
    reason: str,
) -> ResearchQualityAssessment:
    """Build a conservative result when evidence is insufficient."""

    return ResearchQualityAssessment(
        methodology_quality="insufficient_evidence",
        evidence_quality="insufficient_evidence",
        research_design="insufficient_evidence",
        limitations_assessment=(
            "The available content does not provide enough "
            "information to assess research limitations."
        ),
        overall_quality="insufficient_evidence",
        confidence_level="not_assessed",
        assessment_status="insufficient_evidence",
        assessment_reason=reason,
        requires_manual_review=True,
    )


def get_content_for_assessment(
    research_source: ResearchSourceResult,
) -> tuple[str, str | None]:
    """
    Select the best available content for quality assessment.

    Returns:
        A tuple containing content and an optional failure reason.
    """

    retrieved = research_source.retrieved_content

    # Retrieval was attempted but failed.
    # Never fall back to the short search snippet in this case.
    if retrieved is not None:

        if retrieved.retrieval_status == "failed":
            return "", (
                "Full content retrieval failed. "
                "The original search snippet is preserved but "
                "cannot be treated as the full research paper. "
                "Manual review is required."
            )

        return retrieved.text.strip(), None

    # Backward compatibility for sources created before
    # the retrieval pipeline was integrated.
    return research_source.source.content.strip(), None


def evaluate_research_quality(
    research_source: ResearchSourceResult,
) -> ResearchQualityAssessment:
    """
    Evaluate preliminary research quality using retrieved content
    whenever it is available.
    """

    content, retrieval_error = get_content_for_assessment(
        research_source
    )

    # Step 1: Handle retrieval failure.
    if retrieval_error:
        return build_insufficient_evidence_result(
            retrieval_error
        )

    # Step 2: Check whether enough research content is available.
    if not has_sufficient_research_content(content):
        return build_insufficient_evidence_result(
            "Available research content is too limited or does not "
            "contain enough research-related information. "
            "Additional research content and manual review are required."
        )

    # Step 3: Initialize the configured LLM.
    llm = get_llm()

    # Step 4: Build the structured assessment chain.
    chain = prompt | llm | parser

    # Step 5: Generate a validated quality assessment.
    assessment = chain.invoke(
        {
            "title": research_source.source.title,
            "url": str(research_source.source.url),
            "content": content,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    # AI-generated assessments must always require human review.
    return assessment.model_copy(
        update={"requires_manual_review": True}
    )
