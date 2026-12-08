
from urllib.parse import urlparse

from app.schemas.source import SearchResult, SourceEvaluation


# Known academic publishers and official research organizations.
ACADEMIC_OR_OFFICIAL_DOMAINS = (
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "nature.com",
    "science.org",
    "nejm.org",
    "thelancet.com",
    "bmj.com",
    "jamanetwork.com",
    "who.int",
    "cdc.gov",
    "nih.gov",
    "springer.com",
)


# Research discovery platforms.
# These platforms help users discover research but are not
# themselves proof of publication quality or peer review.
RESEARCH_DISCOVERY_DOMAINS = (
    "semanticscholar.org",
)


# Stronger research-related phrases.
# Generic words such as "paper" and "journal" are intentionally excluded.
ACADEMIC_TITLE_INDICATORS = (
    "systematic review",
    "meta-analysis",
    "peer-reviewed",
    "randomized controlled trial",
    "randomised controlled trial",
    "literature review",
    "empirical study",
    "research study",
    "case-control study",
    "cohort study",
)


def domain_matches(domain: str, known_domains: tuple[str, ...]) -> bool:
    """Check a domain and its subdomains safely."""

    return any(
        domain == known_domain
        or domain.endswith("." + known_domain)
        for known_domain in known_domains
    )


def get_relevance_level(score: float) -> str:
    """Classify search relevance, not source credibility."""

    if score >= 0.80:
        return "high"

    if score >= 0.60:
        return "medium"

    return "low"


def evaluate_source(
    source: SearchResult,
) -> SourceEvaluation:
    """
    Perform preliminary, rule-based source evaluation.

    Domain and title indicators are preliminary signals only.
    They do not prove source credibility or peer review.
    """

    parsed_url = urlparse(str(source.url))
    domain = (parsed_url.hostname or "").lower()

    title = source.title.lower()

    indicators = []

    # Check known academic publishers and official organizations.
    is_known_domain = domain_matches(
        domain,
        ACADEMIC_OR_OFFICIAL_DOMAINS,
    )

    if is_known_domain:
        indicators.append(
            "Domain matches a known academic publisher "
            "or official research organization."
        )

    # Check government and international organization domains.
    is_official_domain = domain.endswith((".gov", ".int"))

    if is_official_domain:
        indicators.append(
            "Domain uses a government or international "
            "organization ending."
        )

    # Check research discovery platforms separately.
    is_research_discovery_platform = domain_matches(
        domain,
        RESEARCH_DISCOVERY_DOMAINS,
    )

    if is_research_discovery_platform:
        indicators.append(
            "Domain matches a research discovery platform. "
            "This does not establish publication quality."
        )

    # Check stronger research-related phrases in the title only.
    matched_indicators = [
        indicator
        for indicator in ACADEMIC_TITLE_INDICATORS
        if indicator in title
    ]

    if matched_indicators:
        indicators.append(
            "Research-related indicators found in title: "
            + ", ".join(matched_indicators)
        )

    # Classify the source using preliminary signals.
    if is_known_domain or is_official_domain:
        source_category = "academic_or_official_candidate"

    elif is_research_discovery_platform or matched_indicators:
        source_category = "research_candidate"

    else:
        source_category = "general_web"

    return SourceEvaluation(
        title=source.title,
        domain=domain,
        relevance_level=get_relevance_level(source.score),
        source_category=source_category,
        credibility_indicators=indicators,
        verification_status="not_verified",
        requires_manual_verification=True,
    )
