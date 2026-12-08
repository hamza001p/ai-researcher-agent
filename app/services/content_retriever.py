
from io import BytesIO
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.schemas.content import RetrievedContent
from app.services.url_validator import is_safe_url


REQUEST_TIMEOUT = 15
MAX_REDIRECTS = 5

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 "
        "(compatible; ResearchAgent/1.0)"
    )
}

REDIRECT_CODES = {301, 302, 303, 307, 308}


def clean_html(html: str) -> str:
    """Extract readable text from HTML."""

    soup = BeautifulSoup(html, "html.parser")

    for element in soup(
        ["script", "style", "nav", "footer", "header", "aside"]
    ):
        element.decompose()

    return soup.get_text(separator=" ", strip=True)


def extract_pdf_text(content: bytes) -> str:
    """Extract text from PDF bytes."""

    reader = PdfReader(BytesIO(content))

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages).strip()


def fetch_safe_response(url: str):
    """Fetch a URL while validating every redirect destination."""

    current_url = url

    for redirect_count in range(MAX_REDIRECTS + 1):
        if not is_safe_url(current_url):
            raise ValueError(
                "URL rejected by security validation."
            )

        response = requests.get(
            current_url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )

        if response.status_code not in REDIRECT_CODES:
            response.raise_for_status()
            return response

        location = response.headers.get("Location")

        if not location:
            raise ValueError(
                "Redirect response has no Location header."
            )

        if redirect_count == MAX_REDIRECTS:
            raise ValueError(
                "Maximum redirect limit exceeded."
            )

        current_url = urljoin(current_url, location)

    raise ValueError("Unable to retrieve URL safely.")


def retrieve_content(url: str) -> RetrievedContent:
    """Retrieve and extract content from an HTML page or PDF."""

    content_type = "unknown"

    try:
        response = fetch_safe_response(url)

        content_header = response.headers.get(
            "Content-Type", ""
        ).lower()

        is_pdf = (
            "application/pdf" in content_header
            or response.url.lower().split("?")[0].endswith(".pdf")
        )

        if is_pdf:
            content_type = "pdf"
            extracted_text = extract_pdf_text(response.content)

        else:
            content_type = "html"
            response.encoding = response.apparent_encoding
            extracted_text = clean_html(response.text)

        if not extracted_text:
            return RetrievedContent.failed(
                url=url,
                content_type=content_type,
                error_message="No readable text could be extracted.",
            )

        return RetrievedContent(
            url=url,
            content_type=content_type,
            text=extracted_text,
            retrieval_status="success",
        )

    except requests.RequestException as error:
        return RetrievedContent.failed(
            url=url,
            content_type=content_type,
            error_message=f"Request failed: {error}",
        )

    except Exception as error:
        return RetrievedContent.failed(
            url=url,
            content_type=content_type,
            error_message=f"Content retrieval failed: {error}",
        )
