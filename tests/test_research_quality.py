
import pytest
from pydantic import ValidationError

from app.schemas.research_quality import ResearchQualityAssessment


def create_quality_assessment():
    return ResearchQualityAssessment(
        methodology_quality="insufficient_evidence",
        evidence_quality="insufficient_evidence",
        research_design="insufficient_evidence",
        limitations_assessment=(
            "The available information does not describe "
            "the study limitations."
        ),
        overall_quality="insufficient_evidence",
        confidence_level="not_assessed",
        assessment_status="insufficient_evidence",
        assessment_reason=(
            "Only a short search description is available. "
            "Full research content is required."
        ),
        requires_manual_review=True,
    )


def test_valid_quality_assessment():
    assessment = create_quality_assessment()

    assert assessment.overall_quality == "insufficient_evidence"
    assert assessment.requires_manual_review is True


def test_invalid_quality_level():
    with pytest.raises(ValidationError):
        ResearchQualityAssessment(
            methodology_quality="excellent",
            evidence_quality="strong",
            research_design="strong",
            limitations_assessment="Study limitations are explained.",
            overall_quality="strong",
            confidence_level="high",
            assessment_status="completed",
            assessment_reason="The research evidence is sufficient.",
            requires_manual_review=False,
        )


def test_extra_fields_are_rejected():
    data = create_quality_assessment().model_dump()
    data["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        ResearchQualityAssessment(**data)


def test_completed_assessment_can_be_created():
    assessment = ResearchQualityAssessment(
        methodology_quality="strong",
        evidence_quality="strong",
        research_design="strong",
        limitations_assessment=(
            "The study clearly explains its limitations."
        ),
        overall_quality="strong",
        confidence_level="high",
        assessment_status="completed",
        assessment_reason=(
            "The full paper provides sufficient methodological "
            "and supporting evidence."
        ),
        requires_manual_review=True,
    )

    assert assessment.assessment_status == "completed"
    assert assessment.overall_quality == "strong"

def test_insufficient_evidence_requires_manual_review():
    data = create_quality_assessment().model_dump()
    data["requires_manual_review"] = False

    with pytest.raises(ValidationError):
        ResearchQualityAssessment(**data)


def test_insufficient_evidence_cannot_have_strong_quality():
    data = create_quality_assessment().model_dump()
    data["overall_quality"] = "strong"

    with pytest.raises(ValidationError):
        ResearchQualityAssessment(**data)


def test_insufficient_evidence_cannot_have_assessed_confidence():
    data = create_quality_assessment().model_dump()
    data["confidence_level"] = "high"

    with pytest.raises(ValidationError):
        ResearchQualityAssessment(**data)


def test_completed_assessment_cannot_have_not_assessed_confidence():
    data = create_quality_assessment().model_dump()
    data["assessment_status"] = "completed"
    data["overall_quality"] = "strong"

    with pytest.raises(ValidationError):
        ResearchQualityAssessment(**data)
