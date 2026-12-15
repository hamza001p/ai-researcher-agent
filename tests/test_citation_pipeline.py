
from app.schemas.citation import ResearchCitation
from app.schemas.citation_verification import CitationVerification
from app.schemas.evidence_mapping import EvidenceSourceMapping
from app.schemas.research_result import ResearchResult
from app.schemas.source import SourceVerification
from app.schemas.synthesis import ResearchSynthesis
from app.services import citation_pipeline


def create_research_result(
    evidence_mappings=None,
):
    """Create a minimal research result for integration tests."""

    return ResearchResult(
        synthesis=ResearchSynthesis.model_construct(),
        evidence_mappings=evidence_mappings or [],
    )


def create_evidence_mapping():
    """Create one evidence mapping with citation metadata."""

    return EvidenceSourceMapping(
        evidence_id="chunk-123",
        source_title="AI Research",
        source_url="https://example.com/research",
        citation=ResearchCitation(
            article_title="AI Research",
            publication_year=2025,
            doi="10.1234/example",
            url="https://example.com/research",
        ),
    )


def create_citation_verification():
    """Create a minimal citation verification result."""

    return CitationVerification.model_construct(
        crossref_verification=SourceVerification.model_construct(),
        missing_metadata_fields=[],
        mismatched_metadata_fields=[],
    )


def test_research_pipeline_adds_citations_and_verification(
    monkeypatch,
):
    research_result = create_research_result(
        [create_evidence_mapping()]
    )

    verification = create_citation_verification()

    monkeypatch.setattr(
        citation_pipeline,
        "research_and_synthesize_with_sources",
        lambda **kwargs: research_result,
    )

    monkeypatch.setattr(
        citation_pipeline,
        "generate_apa_citation",
        lambda citation: "AI Research. (2025).",
    )

    monkeypatch.setattr(
        citation_pipeline,
        "verify_citation",
        lambda citation: verification,
    )

    result = citation_pipeline.research_and_synthesize_with_citations(
        query="AI in healthcare",
        k=10,
        top_n=3,
        source_category="research_candidate",
        verification_status="metadata_matched",
    )

    assert isinstance(result, ResearchResult)
    assert len(result.evidence_mappings) == 1

    mapping = result.evidence_mappings[0]

    assert mapping.evidence_id == "chunk-123"
    assert mapping.apa_citation == "AI Research. (2025)."
    assert mapping.citation_verification == verification


def test_research_pipeline_handles_no_evidence(
    monkeypatch,
):
    research_result = create_research_result()

    monkeypatch.setattr(
        citation_pipeline,
        "research_and_synthesize_with_sources",
        lambda **kwargs: research_result,
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError(
            "Citation services should not run without evidence."
        )

    monkeypatch.setattr(
        citation_pipeline,
        "generate_apa_citation",
        unexpected_call,
    )

    monkeypatch.setattr(
        citation_pipeline,
        "verify_citation",
        unexpected_call,
    )

    result = citation_pipeline.research_and_synthesize_with_citations(
        query="AI in healthcare",
    )

    assert isinstance(result, ResearchResult)
    assert result.evidence_mappings == []
