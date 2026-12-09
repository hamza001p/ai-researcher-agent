
from urllib.parse import urlparse

from app.schemas.research import ResearchPlan
from app.schemas.source import ResearchSourceResult

from app.services.content_retriever import retrieve_content
from app.services.source_ranker import rank_sources
from app.services.research_quality_evaluator import (
    evaluate_research_quality,
)
from app.services.web_search import search_web
from app.services.source_evaluator import evaluate_source
from app.services.source_verifier import verify_source
from app.schemas.source import (
    ResearchSourceResult,
    RankedResearchSource,
)


DISCOVERY_PLATFORMS = {
    "researchgate.net",
    "semanticscholar.org",
    "academia.edu",
}


def generate_search_queries(
    plan: ResearchPlan,
    max_queries: int = 7,
) -> list[str]:

    if not 1 <= max_queries <= 10:
        raise ValueError(
            "max_queries must be between 1 and 10."
        )

    queries = [plan.topic.strip()]

    for question in plan.research_questions:
        query = f"{plan.topic} {question}".strip()
        queries.append(query)

    keyword_query = (
        f"{plan.topic} {' '.join(plan.keywords[:4])}".strip()
    )
    queries.append(keyword_query)

    unique_queries = []
    seen_queries = set()

    for query in queries:
        normalized_query = query.lower()

        if normalized_query not in seen_queries:
            unique_queries.append(query)
            seen_queries.add(normalized_query)

    return unique_queries[:max_queries]


def get_verified_doi(
    research_source: ResearchSourceResult,
) -> str | None:
    """
    Return DOI only when Crossref metadata matched successfully.
    """

    verification = research_source.verification

    if verification.verification_status != "metadata_matched":
        return None

    if not verification.doi:
        return None

    doi = verification.doi.strip().lower()

    doi = doi.removeprefix("https://doi.org/")
    doi = doi.removeprefix("http://doi.org/")
    doi = doi.removeprefix("https://dx.doi.org/")
    doi = doi.removeprefix("doi:")

    return doi.rstrip(".,;:)]}")


def get_source_preference(
    research_source: ResearchSourceResult,
) -> tuple[int, float, float]:
    """
    Prefer original publication pages over discovery platforms.
    Use relevance and title similarity as tie-breakers.
    """

    domain = urlparse(
        str(research_source.source.url)
    ).hostname or ""

    domain = domain.lower()

    is_discovery_platform = any(
        domain == platform or domain.endswith("." + platform)
        for platform in DISCOVERY_PLATFORMS
    )

    canonical_preference = (
        0 if is_discovery_platform else 1
    )

    relevance_score = research_source.source.score

    title_match_score = (
        research_source.verification.title_match_score or 0
    )

    return (
        canonical_preference,
        relevance_score,
        title_match_score,
    )


def deduplicate_verified_publications(
    sources: list[ResearchSourceResult],
) -> list[ResearchSourceResult]:
    """
    Remove duplicate publications using verified DOI.
    Keep the preferred source when duplicate DOIs are found.
    """

    unique_sources = []
    doi_to_index = {}

    for source in sources:

        doi = get_verified_doi(source)

        # No verified DOI: retain the source.
        if not doi:
            unique_sources.append(source)
            continue

        # First occurrence of this DOI.
        if doi not in doi_to_index:
            doi_to_index[doi] = len(unique_sources)
            unique_sources.append(source)
            continue

        # Duplicate DOI: compare source quality.
        existing_index = doi_to_index[doi]
        existing_source = unique_sources[existing_index]

        if (
            get_source_preference(source)
            > get_source_preference(existing_source)
        ):
            unique_sources[existing_index] = source

    return unique_sources


def search_research_plan(
    plan: ResearchPlan,
    max_results_per_query: int = 3,
    max_queries: int = 7,
    max_sources: int = 10,
) -> list[ResearchSourceResult]:
    """
    Search, verify, deduplicate, retrieve, and evaluate research sources.

    max_sources limits the number of unique publications processed.
    """

    if not 1 <= max_results_per_query <= 10:
        raise ValueError(
            "max_results_per_query must be between 1 and 10."
        )

    if not 1 <= max_sources <= 50:
        raise ValueError(
            "max_sources must be between 1 and 50."
        )

    queries = generate_search_queries(
        plan,
        max_queries=max_queries,
    )

    collected_sources = []
    seen_urls = set()

    for query in queries:

        response = search_web(
            query,
            max_results=max_results_per_query,
        )

        for source in response.results:

            normalized_url = (
                str(source.url).rstrip("/").lower()
            )

            if normalized_url in seen_urls:
                continue

            seen_urls.add(normalized_url)

            # Step 1: Evaluate source relevance.
            evaluation = evaluate_source(source)

            # Step 2: Verify publication metadata.
            verification = verify_source(source)

            # Step 3: Combine source information.
            research_source = ResearchSourceResult(
                search_query=query,
                source=source,
                evaluation=evaluation,
                verification=verification,
            )

            collected_sources.append(research_source)

    # Step 4: Remove duplicate publications using verified DOI.
    unique_publications = deduplicate_verified_publications(
        collected_sources
    )

    # Step 5: Apply the source processing limit.
    unique_publications = unique_publications[:max_sources]

    # Step 6: Retrieve full content for unique publications.
    for research_source in unique_publications:
        research_source.retrieved_content = retrieve_content(
            str(research_source.source.url)
        )

    # Step 7: Evaluate research quality using retrieved content.
    for research_source in unique_publications:
        quality_assessment = evaluate_research_quality(
            research_source
        )

        research_source.quality_assessment = quality_assessment

    return unique_publications

def search_and_rank_research_plan(
    plan: ResearchPlan,
    max_results_per_query: int = 3,
    max_queries: int = 7,
    max_sources: int = 10,
) -> list[RankedResearchSource]:
    
    """
    Run the complete research pipeline and return ranked sources.
    """

    research_sources = search_research_plan(
        plan=plan,
        max_results_per_query=max_results_per_query,
        max_queries=max_queries,
        max_sources=max_sources,
    )

    return rank_sources(research_sources)
