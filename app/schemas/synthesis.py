
from typing import Literal

from pydantic import BaseModel, ConfigDict


ConfidenceLevel = Literal[
    "high",
    "medium",
    "low",
]


class EvidenceReference(BaseModel):
    """References an actual retrieved evidence chunk."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    evidence_id: str
    explanation: str


class SynthesizedFinding(BaseModel):
    """Represents a research claim supported by evidence."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    claim: str
    supporting_evidence: list[EvidenceReference]


class EvidenceConflict(BaseModel):
    """Represents conflicting findings across research evidence."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    conflicting_findings: list[str]
    evidence_references: list[EvidenceReference]


class ResearchSynthesis(BaseModel):
    """Stores the structured research synthesis."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    main_answer: str
    key_findings: list[SynthesizedFinding]
    evidence_conflicts: list[EvidenceConflict]
    limitations: list[str]
    unanswered_questions: list[str]
    overall_confidence: ConfidenceLevel
    insufficient_evidence: bool
