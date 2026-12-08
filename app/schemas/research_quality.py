
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


QualityLevel = Literal[
    "strong",
    "moderate",
    "weak",
    "insufficient_evidence",
]

AssessmentStatus = Literal[
    "completed",
    "insufficient_evidence",
]


class ResearchQualityAssessment(BaseModel):
    """
    Stores an evidence-based assessment of research quality.
    """

    model_config = ConfigDict(extra="forbid")

    methodology_quality: QualityLevel

    evidence_quality: QualityLevel

    research_design: QualityLevel

    limitations_assessment: str = Field(
        min_length=10,
        description="Assessment of the research limitations.",
    )

    overall_quality: QualityLevel

    confidence_level: Literal[
        "high",
        "medium",
        "low",
        "not_assessed",
    ]

    assessment_status: AssessmentStatus

    assessment_reason: str = Field(
        min_length=10,
        description="Explanation supporting the assessment.",
    )

    requires_manual_review: bool

    @model_validator(mode="after")
    def validate_assessment_consistency(self):

        if self.assessment_status == "insufficient_evidence":

            if self.overall_quality != "insufficient_evidence":
                raise ValueError(
                    "Overall quality must be insufficient_evidence "
                    "when assessment evidence is insufficient."
                )

            if self.confidence_level != "not_assessed":
                raise ValueError(
                    "Confidence must be not_assessed "
                    "when evidence is insufficient."
                )

            if not self.requires_manual_review:
                raise ValueError(
                    "Manual review is required when evidence is insufficient."
                )

        if self.assessment_status == "completed":

            if self.overall_quality == "insufficient_evidence":
                raise ValueError(
                    "Completed assessment cannot have "
                    "insufficient_evidence as overall quality."
                )

            if self.confidence_level == "not_assessed":
                raise ValueError(
                    "Completed assessment must have an assessed confidence level."
                )

        return self
