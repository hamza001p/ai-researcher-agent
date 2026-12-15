

from app.schemas.citation import ResearchCitation


def format_author_name(author) -> str:
    """Format one author's name using APA 7 initials."""

    if author.literal_name:
        return author.literal_name

    family_name = author.family_name or ""
    given_name = author.given_name or ""

    if not family_name:
        return given_name

    initials = [
        f"{part[0].upper()}."
        for part in given_name.split()
        if part
    ]

    if initials:
        return f"{family_name}, {' '.join(initials)}"

    return family_name


def format_authors(authors: list) -> str:
    """Format authors according to APA 7 author-list rules."""

    formatted_authors = [
        format_author_name(author)
        for author in authors
    ]

    formatted_authors = [
        author for author in formatted_authors if author
    ]

    count = len(formatted_authors)

    if count == 0:
        return ""

    if count == 1:
        return formatted_authors[0]

    if count == 2:
        return (
            f"{formatted_authors[0]}, "
            f"& {formatted_authors[1]}"
        )

    if count <= 20:
        return (
            ", ".join(formatted_authors[:-1])
            + f", & {formatted_authors[-1]}"
        )

    # APA 7: first 19 authors, ellipsis, and final author.
    return (
        ", ".join(formatted_authors[:19])
        + ", ... "
        + formatted_authors[-1]
    )


def format_publication_year(year: int | None) -> str:
    """Format publication year or APA's no-date indicator."""

    if year is None:
        return "(n.d.)"

    return f"({year})"


def convert_to_sentence_case(title: str) -> str:
    """Preserve supplied bibliographic title capitalization."""

    return title.strip()


def format_doi_or_url(
    doi: str | None,
    url: str | None,
) -> str:
    """Prefer a DOI link, otherwise use the source URL."""

    if doi:
        doi = doi.strip()

        if doi.startswith("https://doi.org/"):
            return doi

        if doi.startswith("http://doi.org/"):
            return "https://" + doi[len("http://"):]

        return f"https://doi.org/{doi.removeprefix('doi:').strip('/')}"

    return url.strip() if url and url.strip() else ""


def generate_apa_citation(
    citation: ResearchCitation,
) -> str:
    """
    Generate an APA 7 reference for a journal article.

    Only available bibliographic metadata is used.
    Missing information is never fabricated.
    """

    if not isinstance(citation, ResearchCitation):
        raise ValueError(
            "Citation must be a ResearchCitation instance."
        )

    authors = format_authors(citation.authors)

    year = format_publication_year(
        citation.publication_year
    )

    article_title = convert_to_sentence_case(
        citation.article_title
    )

    parts = []

    if authors:
        parts.append(f"{authors} {year}.")
    else:
        parts.append(f"{article_title}. {year}.")
        article_title = ""

    if article_title:
        parts.append(f"{article_title}.")

    publication = ""

    if citation.publication_name and citation.volume:
        publication = (
            f"*{citation.publication_name}, "
            f"{citation.volume}*"
        )
    elif citation.publication_name:
        publication = f"*{citation.publication_name}*"
    elif citation.volume:
        publication = f"*{citation.volume}*"

    if citation.issue:
        publication += f"({citation.issue})"

    if citation.page:
        publication += (
            f", {citation.page}"
            if publication
            else citation.page
        )

    if publication:
        parts.append(f"{publication}.")

    doi_or_url = format_doi_or_url(
        citation.doi,
        citation.url,
    )

    if doi_or_url:
        parts.append(doi_or_url)

    return " ".join(parts)
