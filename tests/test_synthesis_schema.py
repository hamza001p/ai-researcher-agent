
import pytest
from pydantic import ValidationError

from app.schemas.synthesis import (
    EvidenceConflict,
    EvidenceReference,
    ResearchSynthesis,
    SynthesizedFinding,
)


def create_valid_synthesis():
    return {
        "main_answer": "Research indicates a positive association.",
        "key_findings": [
            {
                "claim": "The study found a positive association.",
                "supporting_evidence": [
                    {
                        "evidence_id": "EVIDENCE_001",
                        "explanation": "The retrieved study reports this association.",
                    }
                ],
            }
        ],
        "evidence_conflicts": [
            {
                "conflicting_findings": [
                    "Study A reports a positive association.",
                    "Study B reports no significant association.",
                ],
                "evidence_references": [
                    {
                        "evidence_id": "EVIDENCE_001",
                        "explanation": "Evidence from Study A.",
                    },
                    {
                        "evidence_id": "EVIDENCE_002",
                        "explanation": "Evidence from Study B.",
                    },
                ],
            }
        ],
        "limitations": ["Limited number of studies."],
        "unanswered_questions": ["How does this relationship vary over time?"],
        "overall_confidence": "medium",
        "insufficient_evidence": False,
    }


def test_valid_research_synthesis():
    synthesis = ResearchSynthesis.model_validate(
        create_valid_synthesis()
    )

    assert synthesis.overall_confidence == "medium"
    assert len(synthesis.key_findings) == 1


def test_invalid_confidence_is_rejected():
    data = create_valid_synthesis()
    data["overall_confidence"] = "very_high"

    with pytest.raises(ValidationError):
        ResearchSynthesis.model_validate(data)


def test_extra_fields_are_rejected():
    data = create_valid_synthesis()
    data["unexpected_field"] = "not allowed"

    with pytest.raises(ValidationError):
        ResearchSynthesis.model_validate(data)


def test_invalid_evidence_reference_is_rejected():
    with pytest.raises(ValidationError):
        EvidenceReference(
            evidence_id=123,
            explanation="Supporting evidence.",
        )


def test_empty_nested_evidence_list_is_valid():
    finding = SynthesizedFinding(
        claim="A research claim.",
        supporting_evidence=[],
    )

    assert finding.supporting_evidence == []


def test_evidence_conflict_model():
    conflict = EvidenceConflict(
        conflicting_findings=[
            "Finding A",
            "Finding B",
        ],
        evidence_references=[
            {
                "evidence_id": "EVIDENCE_001",
                "explanation": "Supporting reference.",
            }
        ],
    )

    assert len(conflict.conflicting_findings) == 2
    assert len(conflict.evidence_references) == 1
