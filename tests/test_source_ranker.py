import pytest
from pydantic import ValidationError
from app.schemas.source import (
    SearchResult,
    SourceEvaluation,
    SourceVerification,
    ResearchSourceResult,
)

from app.schemas.research_quality import ResearchQualityAssessment


from app.services.source_ranker import (
    calculate_ranking_score,
    get_ranking_label,
    rank_sources,
)


def create_quality_assessment(
    quality="strong",
    requires_manual_review=False,
):
    return ResearchQualityAssessment(
        methodology_quality=quality,
        evidence_quality=quality,
        research_design=quality,
        limitations_assessment=(
            "Research limitations have been assessed."
        ),
        overall_quality=quality,
        confidence_level="high",
        assessment_status="completed",
        assessment_reason=(
            "Sufficient research information is available."
        ),
        requires_manual_review=requires_manual_review,
    )


def create_research_source(
    score=0.90,
    verification_status="metadata_matched",
    source_category="academic_or_official_candidate",
    requires_manual_verification=True,
    quality="strong",
    quality_manual_review=False,
):
    source = SearchResult(
        title="AI in Healthcare Research",
        url="https://example.com/research",
        content="Research about AI in healthcare.",
        score=score,
    )

    evaluation = SourceEvaluation(
        title=source.title,
        domain="example.com",
        relevance_level="high",
        source_category=source_category,
        credibility_indicators=["journal"],
        verification_status="not_verified",
        requires_manual_verification=requires_manual_verification,
    )

    verification = SourceVerification(
        verification_status=verification_status,
        verification_method="title",
        verification_note="Test verification result.",
    )

    return ResearchSourceResult(
        search_query="AI in healthcare",
        source=source,
        evaluation=evaluation,
        verification=verification,
        quality_assessment=create_quality_assessment(
            quality=quality,
            requires_manual_review=quality_manual_review,
        ),
    )


def test_calculate_ranking_score():
    research_source = create_research_source()

    score, breakdown = calculate_ranking_score(research_source)

    assert score == 97.0
    assert breakdown["relevance"] == 27.0
    assert breakdown["publication_metadata_match"] == 15
    assert breakdown["source_category"] == 10
    assert breakdown["research_quality"] == 45


def test_unverified_source_gets_zero_metadata_points():
    research_source = create_research_source(
        verification_status="not_found",
    )

    score, breakdown = calculate_ranking_score(research_source)

    assert breakdown["publication_metadata_match"] == 0
    assert score == 82.0


def test_get_ranking_label():
    assert get_ranking_label(85) == "high_priority"
    assert get_ranking_label(65) == "medium_priority"
    assert get_ranking_label(40) == "low_priority"


def test_rank_sources_orders_highest_first():
    low_source = create_research_source(
        score=0.50,
        verification_status="not_found",
        source_category="general_web",
        quality="weak",
    )

    high_source = create_research_source(
        score=0.95,
        verification_status="metadata_matched",
        quality="strong",
    )

    results = rank_sources([low_source, high_source])

    assert len(results) == 2
    assert results[0].ranking_score > results[1].ranking_score


def test_unverified_source_requires_manual_review():
    research_source = create_research_source(
        verification_status="not_found",
    )

    results = rank_sources([research_source])

    assert results[0].requires_manual_review is True


def test_metadata_matched_source_still_requires_credibility_review():
    research_source = create_research_source(
        verification_status="metadata_matched",
        requires_manual_verification=True,
    )

    results = rank_sources([research_source])

    assert results[0].requires_manual_review is True


def test_manual_review_not_required_when_all_checks_pass():
    research_source = create_research_source(
        verification_status="metadata_matched",
        requires_manual_verification=False,
        quality="strong",
        quality_manual_review=False,
    )

    results = rank_sources([research_source])

    assert results[0].requires_manual_review is False


def test_weak_research_gets_quality_penalty():
    research_source = create_research_source(
        quality="weak",
    )

    score, breakdown = calculate_ranking_score(research_source)

    assert breakdown["research_quality"] == 5
    assert score == 57.0



def test_insufficient_evidence_gets_zero_quality_points():
    research_source = create_research_source()

    research_source.quality_assessment = ResearchQualityAssessment(
        methodology_quality="insufficient_evidence",
        evidence_quality="insufficient_evidence",
        research_design="insufficient_evidence",
        limitations_assessment=(
            "Available information is insufficient."
        ),
        overall_quality="insufficient_evidence",
        confidence_level="not_assessed",
        assessment_status="insufficient_evidence",
        assessment_reason=(
            "The available source content is insufficient."
        ),
        requires_manual_review=True,
    )

    score, breakdown = calculate_ranking_score(research_source)

    assert breakdown["research_quality"] == 0
    assert score == 52.0


def test_missing_quality_assessment_requires_manual_review():
    research_source = create_research_source()
    research_source.quality_assessment = None

    results = rank_sources([research_source])

    assert results[0].ranking_breakdown["research_quality"] == 0
    assert results[0].requires_manual_review is True
def test_maximum_ranking_score_is_100():
    research_source = create_research_source(
        score=1.0,
        verification_status="metadata_matched",
        source_category="academic_or_official_candidate",
        quality="strong",
    )

    score, breakdown = calculate_ranking_score(research_source)

    assert score == 100.0
    assert sum(breakdown.values()) == 100.0


def test_minimum_valid_ranking_score_is_3():
    research_source = create_research_source(
        score=0.0,
        verification_status="not_found",
        source_category="general_web",
    )

    research_source.quality_assessment = ResearchQualityAssessment(
        methodology_quality="insufficient_evidence",
        evidence_quality="insufficient_evidence",
        research_design="insufficient_evidence",
        limitations_assessment="Insufficient information.",
        overall_quality="insufficient_evidence",
        confidence_level="not_assessed",
        assessment_status="insufficient_evidence",
        assessment_reason="Insufficient research content.",
        requires_manual_review=True,
    )

    score, breakdown = calculate_ranking_score(research_source)

    assert score == 3.0
    assert breakdown["relevance"] == 0
    assert breakdown["publication_metadata_match"] == 0
    assert breakdown["source_category"] == 3
    assert breakdown["research_quality"] == 0

def test_invalid_source_category_is_rejected():
    with pytest.raises(ValidationError):
        create_research_source(
            source_category="unknown_category",
        )