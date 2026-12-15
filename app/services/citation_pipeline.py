
from app.schemas.research_result import ResearchResult
from app.services.citation_generator import generate_apa_citation
from app.services.citation_verifier import verify_citation
from app.services.research_pipeline import (
    research_and_synthesize_with_sources,
)


def research_and_synthesize_with_citations(
    query: str,
    k: int = 20,
    top_n: int = 5,
    source_category: str | None = None,
    verification_status: str | None = None,
) -> ResearchResult:
    """
    Run research synthesis and enrich evidence mappings
    with APA 7 citations and Crossref verification.
    """

    research_result = research_and_synthesize_with_sources(
        query=query,
        k=k,
        top_n=top_n,
        source_category=source_category,
        verification_status=verification_status,
    )

    enriched_mappings = []

    for mapping in research_result.evidence_mappings:
        apa_citation = generate_apa_citation(
            mapping.citation
        )

        citation_verification = verify_citation(
            mapping.citation
        )

        enriched_mapping = mapping.model_copy(
            update={
                "apa_citation": apa_citation,
                "citation_verification": citation_verification,
            }
        )

        enriched_mappings.append(enriched_mapping)

    return research_result.model_copy(
        update={
            "evidence_mappings": enriched_mappings,
        }
    )
