
from app.schemas.source import (
    RankedResearchSource,
    ResearchSourceResult,
)


CATEGORY_POINTS = {
    "academic_or_official_candidate": 10,
    "research_candidate": 7,
    "general_web": 3,
}


QUALITY_POINTS = {
    "strong": 45,
    "moderate": 30,
    "weak": 5,
    "insufficient_evidence": 0,
}


def calculate_ranking_score(
    research_source: ResearchSourceResult,
) -> tuple[float, dict[str, float]]:

    # 1. Search relevance: maximum 30 points
    relevance_points = research_source.source.score * 30

    # 2. Publication metadata match: maximum 15 points
    metadata_points = (
        15
        if research_source.verification.verification_status
        == "metadata_matched"
        else 0
    )

    # 3. Source category: maximum 10 points
    category_points = CATEGORY_POINTS.get(
        research_source.evaluation.source_category,
        0,
    )

    # 4. Research quality: maximum 45 points
    quality_assessment = research_source.quality_assessment

    quality_level = (
        quality_assessment.overall_quality
        if quality_assessment is not None
        else "insufficient_evidence"
    )

    quality_points = QUALITY_POINTS[quality_level]

    breakdown = {
        "relevance": round(relevance_points, 2),
        "publication_metadata_match": metadata_points,
        "source_category": category_points,
        "research_quality": quality_points,
    }

    total_score = round(sum(breakdown.values()), 2)

    return total_score, breakdown


def get_ranking_label(score: float) -> str:

    if score >= 80:
        return "high_priority"

    if score >= 60:
        return "medium_priority"

    return "low_priority"


def rank_sources(
    sources: list[ResearchSourceResult],
) -> list[RankedResearchSource]:

    ranked_sources = []

    for source in sources:

        score, breakdown = calculate_ranking_score(source)

        quality_assessment = source.quality_assessment

        # Missing or insufficient assessment always requires review.
        quality_requires_review = (
            quality_assessment is None
            or quality_assessment.overall_quality
            in ("weak", "insufficient_evidence")
            or quality_assessment.requires_manual_review
        )

        # Metadata verification alone does not establish credibility.
        requires_manual_review = (
            source.verification.verification_status
            != "metadata_matched"
            or source.evaluation.requires_manual_verification
            or quality_requires_review
        )

        ranked_source = RankedResearchSource(
            research_source=source,
            ranking_score=score,
            ranking_label=get_ranking_label(score),
            ranking_breakdown=breakdown,
            requires_manual_review=requires_manual_review,
        )

        ranked_sources.append(ranked_source)

    ranked_sources.sort(
        key=lambda item: item.ranking_score,
        reverse=True,
    )

    return ranked_sources
