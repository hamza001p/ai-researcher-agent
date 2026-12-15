
import pytest

from langchain_core.documents import Document

from app.schemas.synthesis import ResearchSynthesis
from app.services.research_synthesizer import (
    validate_evidence_references,
)
from app.services.vector_store import _generate_chunk_ids


def create_synthesis(evidence_id):
    return ResearchSynthesis(
        main_answer="Research indicates a positive association.",
        key_findings=[
            {
                "claim": "A positive association was reported.",
                "supporting_evidence": [
                    {
                        "evidence_id": evidence_id,
                        "explanation": "The retrieved research supports this claim.",
                    }
                ],
            }
        ],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="medium",
        insufficient_evidence=False,
    )


def create_retrieved_chunk():
    document = Document(
        page_content="Research shows a positive association.",
        metadata={
            "source_url": "https://example.com/research",
            "chunk_index": 0,
        },
    )

    return document, 0.25


def test_valid_evidence_reference_is_accepted():
    chunk = create_retrieved_chunk()
    document = chunk[0]

    evidence_id = _generate_chunk_ids([document])[0]

    synthesis = create_synthesis(evidence_id)

    result = validate_evidence_references(
        synthesis,
        [chunk],
    )

    assert result == synthesis


def test_nonexistent_evidence_reference_is_rejected():
    synthesis = create_synthesis("invalid-evidence-id")

    with pytest.raises(
        ValueError,
        match="evidence IDs that were not retrieved",
    ):
        validate_evidence_references(
            synthesis,
            [create_retrieved_chunk()],
        )


def test_evidence_reference_is_rejected_when_no_chunks_exist():
    synthesis = create_synthesis("EVIDENCE_001")

    with pytest.raises(
        ValueError,
        match="evidence IDs that were not retrieved",
    ):
        validate_evidence_references(
            synthesis,
            [],
        )


def test_invalid_retrieved_chunk_format_is_rejected():
    synthesis = create_synthesis("EVIDENCE_001")

    with pytest.raises(
        ValueError,
        match="Each retrieved chunk must contain a Document and its score",
    ):
        validate_evidence_references(
            synthesis,
            ["invalid chunk"],
        )


def test_conflict_evidence_references_are_also_validated():
    chunk = create_retrieved_chunk()
    document = chunk[0]

    evidence_id = _generate_chunk_ids([document])[0]

    synthesis = ResearchSynthesis(
        main_answer="Research findings are conflicting.",
        key_findings=[],
        evidence_conflicts=[
            {
                "conflicting_findings": [
                    "Study A reports a positive result.",
                    "Study B reports a negative result.",
                ],
                "evidence_references": [
                    {
                        "evidence_id": evidence_id,
                        "explanation": "Retrieved research evidence.",
                    }
                ],
            }
        ],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="low",
        insufficient_evidence=False,
    )

    result = validate_evidence_references(
        synthesis,
        [chunk],
    )

    assert result == synthesis

from unittest.mock import MagicMock, patch

from app.services.research_synthesizer import synthesize_research


def test_synthesize_research_uses_structured_llm_output():
    chunk = create_retrieved_chunk()
    document = chunk[0]

    evidence_id = _generate_chunk_ids([document])[0]
    expected_synthesis = create_synthesis(evidence_id)

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_synthesis

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "app.services.research_synthesizer.get_llm",
        return_value=mock_llm,
    ):
        result = synthesize_research(
            query="What does the research indicate?",
            retrieved_chunks=[chunk],
        )

    assert result == expected_synthesis

    mock_llm.with_structured_output.assert_called_once_with(
        ResearchSynthesis
    )

    mock_structured_llm.invoke.assert_called_once()


def test_synthesize_research_rejects_invalid_evidence_id():
    chunk = create_retrieved_chunk()

    invalid_synthesis = create_synthesis("INVALID_ID")

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = invalid_synthesis

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "app.services.research_synthesizer.get_llm",
        return_value=mock_llm,
    ):
        with pytest.raises(
            ValueError,
            match="evidence IDs that were not retrieved",
        ):
            synthesize_research(
                query="Research question",
                retrieved_chunks=[chunk],
            )


def test_synthesize_research_does_not_call_llm_without_evidence():
    with patch(
        "app.services.research_synthesizer.get_llm"
    ) as mock_get_llm:
        result = synthesize_research(
            query="Research question",
            retrieved_chunks=[],
        )

    assert result.insufficient_evidence is True
    assert result.overall_confidence == "low"
    assert result.key_findings == []

    mock_get_llm.assert_not_called()


def test_synthesize_research_rejects_empty_query():
    with patch(
        "app.services.research_synthesizer.get_llm"
    ) as mock_get_llm:
        with pytest.raises(
            ValueError,
            match="Query cannot be empty",
        ):
            synthesize_research(
                query="   ",
                retrieved_chunks=[create_retrieved_chunk()],
            )

    mock_get_llm.assert_not_called()


def test_synthesize_research_passes_evidence_context_to_llm():
    chunk = create_retrieved_chunk()
    document = chunk[0]

    evidence_id = _generate_chunk_ids([document])[0]
    expected_synthesis = create_synthesis(evidence_id)

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_synthesis

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "app.services.research_synthesizer.get_llm",
        return_value=mock_llm,
    ):
        synthesize_research(
            query="Research question",
            retrieved_chunks=[chunk],
        )

    messages = mock_structured_llm.invoke.call_args.args[0]

    assert "Research question" in messages[1].content
    assert evidence_id in messages[1].content
    assert document.page_content in messages[1].content
def test_validate_evidence_references_rejects_finding_without_evidence():
    synthesis = ResearchSynthesis(
        main_answer="Research answer",
        key_findings=[
            {
                "claim": "An unsupported research claim",
                "supporting_evidence": [],
            }
        ],
        evidence_conflicts=[],
        limitations=[],
        unanswered_questions=[],
        overall_confidence="low",
        insufficient_evidence=False,
    )

    retrieved_chunks = [create_retrieved_chunk()]

    with pytest.raises(
        ValueError,
        match="Every key finding must have at least one supporting evidence reference",
    ):
        validate_evidence_references(
            synthesis=synthesis,
            retrieved_chunks=retrieved_chunks,
        )