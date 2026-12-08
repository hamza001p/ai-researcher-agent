import json
import os
import re

from difflib import SequenceMatcher
import time as time_module
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from app.schemas.source import SearchResult, SourceVerification


CROSSREF_API = "https://api.crossref.org"


def normalize_title(title: str) -> str:
    """Normalize titles before comparing them."""

    return " ".join(
        re.sub(r"[^a-z0-9 ]", " ", title.lower()).split()
    )


def calculate_title_similarity(
    original_title: str,
    matched_title: str,
) -> float:
    """Calculate title similarity between two publications."""

    return SequenceMatcher(
        None,
        normalize_title(original_title),
        normalize_title(matched_title),
    ).ratio()



import re
from urllib.parse import urlparse, unquote


def extract_doi(source: SearchResult) -> str | None:
    """
    Extract DOI only from a DOI resolver URL.
    Do not extract DOI from arbitrary article content,
    because it may contain references to unrelated papers.
    """

    parsed_url = urlparse(str(source.url))
    hostname = parsed_url.hostname or ""

    trusted_doi_hosts = {
        "doi.org",
        "www.doi.org",
        "dx.doi.org",
    }

    if hostname.lower() not in trusted_doi_hosts:
        return None

    doi = unquote(parsed_url.path.lstrip("/")).strip()

    match = re.match(
        r"^(10\.\d{4,9}/\S+)$",
        doi,
        re.IGNORECASE,
    )

    if not match:
        return None

    return match.group(1).rstrip(".,;:)]}")




def fetch_crossref_metadata(
    endpoint: str,
    params: dict | None = None,
) -> dict:

    url = f"{CROSSREF_API}/{endpoint}"

    if params:
        url = f"{url}?{urlencode(params)}"

    headers = {
        "User-Agent": "AIResearcherAgent/1.0"
    }

    mailto = os.getenv("CROSSREF_MAILTO")

    if mailto:
        headers["User-Agent"] += f" (mailto:{mailto})"

    request = Request(url, headers=headers)

    # Retry up to 3 times if Crossref rate-limits us.
    for attempt in range(3):

        # Conservative delay between requests.
        time_module.sleep(1)

        try:
            with urlopen(request, timeout=15) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:

            if error.code != 429 or attempt == 2:
                raise

            retry_after = error.headers.get("Retry-After")

            try:
                delay = float(retry_after) if retry_after else 2 ** (attempt + 1)
            except ValueError:
                delay = 2 ** (attempt + 1)

            time_module.sleep(min(delay, 30))

            raise RuntimeError("Crossref request failed after retries.")



def get_publication_year(metadata: dict) -> int | None:
    """Extract publication year from Crossref metadata."""

    date_info = (
        metadata.get("published-print")
        or metadata.get("published-online")
        or metadata.get("issued")
    )

    if not date_info:
        return None

    date_parts = date_info.get("date-parts", [])

    if not date_parts or not date_parts[0]:
        return None

    return date_parts[0][0]


def build_verification_result(
    status: str,
    method: str,
    note: str,
    metadata: dict | None = None,
    similarity: float | None = None,
    doi: str | None = None,
) -> SourceVerification:

    metadata = metadata or {}

    titles = metadata.get("title", [])
    publications = metadata.get("container-title", [])

    return SourceVerification(
        verification_status=status,
        verification_method=method,
        doi=doi or metadata.get("DOI"),
        matched_title=titles[0] if titles else None,
        publication_name=(
            publications[0] if publications else None
        ),
        publisher=metadata.get("publisher"),
        publication_year=get_publication_year(metadata),
        title_match_score=similarity,
        verification_note=note,
    )


def verify_source(
    source: SearchResult,
    minimum_similarity: float = 0.90,
) -> SourceVerification:
    """
    Check whether publication metadata can be matched in Crossref.

    A metadata match does not prove peer review or research quality.
    """

    doi = extract_doi(source)

    try:
        # Method 1: Exact DOI lookup.
        if doi:

            encoded_doi = quote(doi, safe="")

            response = fetch_crossref_metadata(
                f"works/{encoded_doi}"
            )

            metadata = response.get("message", {})

            titles = metadata.get("title", [])

            if not titles:
                return build_verification_result(
                    status="metadata_mismatch",
                    method="doi",
                    note="DOI record was found but title metadata is missing.",
                    metadata=metadata,
                    doi=doi,
                )

            matched_title = titles[0]

            similarity = calculate_title_similarity(
                source.title,
                matched_title,
            )

            if similarity >= minimum_similarity:
                return build_verification_result(
                    status="metadata_matched",
                    method="doi",
                    note="DOI record found and title similarity passed.",
                    metadata=metadata,
                    similarity=similarity,
                    doi=doi,
                )

            return build_verification_result(
                status="metadata_mismatch",
                method="doi",
                note="DOI exists, but its registered title does not sufficiently match.",
                metadata=metadata,
                similarity=similarity,
                doi=doi,
            )

        # Method 2: Search Crossref using bibliographic title.
        response = fetch_crossref_metadata(
            "works",
            params={
                "query.bibliographic": source.title,
                "rows": 1,
            },
        )

        items = response.get("message", {}).get("items", [])

        if not items:
            return build_verification_result(
                status="not_found",
                method="title",
                note="No matching Crossref metadata record was found.",
            )

        metadata = items[0]
        titles = metadata.get("title", [])

        if not titles:
            return build_verification_result(
                status="not_found",
                method="title",
                note="Crossref returned a result without a title.",
            )

        matched_title = titles[0]

        similarity = calculate_title_similarity(
            source.title,
            matched_title,
        )

        if similarity >= minimum_similarity:
            return build_verification_result(
                status="metadata_matched",
                method="title",
                note="A sufficiently similar publication title was found in Crossref.",
                metadata=metadata,
                similarity=similarity,
            )

        return build_verification_result(
            status="not_found",
            method="title",
            note="Crossref returned results, but title similarity was below the threshold.",
            metadata=metadata,
            similarity=similarity,
        )

    except HTTPError as error:
        if error.code == 404:
            return build_verification_result(
                status="not_found",
                method="doi" if doi else "title",
                note="Crossref did not find the requested metadata record.",
                doi=doi,
            )

        return build_verification_result(
            status="lookup_error",
            method="doi" if doi else "title",
            note=f"Crossref HTTP error: {error.code}",
            doi=doi,
        )

    except (URLError, TimeoutError, OSError, ValueError) as error:
        return build_verification_result(
            status="lookup_error",
            method="doi" if doi else "title",
            note=f"Crossref lookup failed: {error}",
            doi=doi,
        )
    