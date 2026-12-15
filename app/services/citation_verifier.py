from app.schemas.citation import ResearchCitation
from app.schemas.source import SearchResult
from app.schemas.citation_verification import CitationVerification
from app.services.source_verifier import verify_source


def normalize_metadata(value: str | None) -> str | None:
    """Normalize metadata strings for comparison."""

    if value is None:
        return None

    return " ".join(value.lower().split())
def normalize_doi(doi: str | None) -> str | None:
    """Normalize DOI values for reliable comparison."""

    if not doi:
        return None

    doi = doi.strip()

    prefixes = (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    )

    for prefix in prefixes:
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break

    return doi.strip().strip("/").lower()


def compare_citation_metadata(
    citation: ResearchCitation,
    crossref,
) -> tuple[list[str], list[str]]:
    """
    Identify missing and mismatched citation metadata.

    Missing fields refer to bibliographic information absent
    from the supplied citation.
    """

    missing_fields = []
    mismatched_fields = []

    comparisons = {
        "article_title": (
            citation.article_title,
            crossref.matched_title,
        ),
        "publication_year": (
            citation.publication_year,
            crossref.publication_year,
        ),
        "publication_name": (
            citation.publication_name,
            crossref.publication_name,
        ),
        "volume": (
            citation.volume,
            crossref.volume,
        ),
        "issue": (
            citation.issue,
            crossref.issue,
        ),
        "page": (
            citation.page,
            crossref.page,
        ),
    }

    for field, (provided, registered) in comparisons.items():

        if provided is None or provided == "":
            missing_fields.append(field)
            continue

        if registered is None or registered == "":
            continue

        if normalize_metadata(str(provided)) != normalize_metadata(
            str(registered)
        ):
            mismatched_fields.append(field)

    if not citation.doi:
        missing_fields.append("doi")
    elif crossref.doi:
        if normalize_doi(citation.doi) != normalize_doi(
            crossref.doi
        ):
            mismatched_fields.append("doi")

    if not citation.authors:
        missing_fields.append("authors")
    elif crossref.authors:
        provided_authors = [
            (
                normalize_metadata(author.given_name),
                normalize_metadata(author.family_name),
                normalize_metadata(author.literal_name),
            )
            for author in citation.authors
        ]

        registered_authors = [
            (
                normalize_metadata(author.given_name),
                normalize_metadata(author.family_name),
                normalize_metadata(author.literal_name),
            )
            for author in crossref.authors
        ]

        if provided_authors != registered_authors:
            mismatched_fields.append("authors")

    return missing_fields, mismatched_fields


def verify_citation(
    citation: ResearchCitation,
) -> CitationVerification:
    """
    Verify citation metadata using the existing Crossref verifier.
    """

    if not isinstance(citation, ResearchCitation):
        raise ValueError(
            "Citation must be a ResearchCitation instance."
        )

    source_url = citation.url

    if citation.doi:
        doi = citation.doi.strip()

        if doi.startswith("https://doi.org/"):
            source_url = doi
        elif doi.startswith("http://doi.org/"):
            source_url = "https://" + doi[len("http://"):]
        else:
            source_url = (
                f"https://doi.org/{doi.removeprefix('doi:').strip('/')}"
            )

    if not source_url:
        raise ValueError(
            "Citation must contain a DOI or source URL."
        )

    source = SearchResult(
        title=citation.article_title,
        url=source_url,
        content="",
        score=0.90,
    )

    crossref_result = verify_source(source)

    missing_fields, mismatched_fields = (
        compare_citation_metadata(
            citation,
            crossref_result,
        )
    )

    return CitationVerification(
        crossref_verification=crossref_result,
        missing_metadata_fields=missing_fields,
        mismatched_metadata_fields=mismatched_fields,
    )