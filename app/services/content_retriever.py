
from io import BytesIO
from urllib.parse import urljoin
import re

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


from app.schemas.content import RetrievedContent
from pypdf.errors import PdfReadError
from app.services.url_validator import is_safe_url


REQUEST_TIMEOUT = 15
MAX_REDIRECTS = 5

# Maximum downloaded response size: 5 MB.
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 100

# Download data in small chunks instead of loading it all at once.
DOWNLOAD_CHUNK_SIZE = 64 * 1024

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 "
        "(compatible; ResearchAgent/1.0)"
    )
}

REDIRECT_CODES = {301, 302, 303, 307, 308}




def clean_html(html: str) -> str:
    """Extract article-focused text while removing common boilerplate."""

    soup = BeautifulSoup(html, "html.parser")

    unwanted_tags = [
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "svg",
        "iframe",
        "form",
        "button",
        "input",
        "select",
        "textarea",
    ]

    for element in soup(unwanted_tags):
        element.decompose()

    # Remove content hidden from users.
    for element in soup.find_all(attrs={"aria-hidden": "true"}):
        element.decompose()

    for element in soup.find_all(hidden=True):
        element.decompose()

    # Remove common cookie, advertising, and sharing containers.
    boilerplate_pattern = re.compile(
        r"cookie|consent|advertisement|social[-_ ]?share|share[-_ ]?buttons?",
        re.IGNORECASE,
    )

    for element in soup.find_all(
        attrs={"class": boilerplate_pattern}
    ):
        element.decompose()

    for element in soup.find_all(id=boilerplate_pattern):
        element.decompose()

    # Remove elements hidden through inline CSS.
    for element in soup.find_all(style=True):
        style = element.get("style", "").lower().replace(" ", "")

        if (
            "display:none" in style
            or "visibility:hidden" in style
        ):
            element.decompose()

    # Prefer the most substantial article container.
    article_elements = soup.find_all("article")

    if article_elements:
        content_container = max(
            article_elements,
            key=lambda element: len(
                element.get_text(separator=" ", strip=True)
            ),
        )

    else:
        # If no article exists, prefer the main content container.
        main_elements = soup.find_all("main")

        if main_elements:
            content_container = max(
                main_elements,
                key=lambda element: len(
                    element.get_text(separator=" ", strip=True)
                ),
            )
        else:
            # Safe fallback for pages without semantic containers.
            content_container = soup.body or soup

    return content_container.get_text(
        separator=" ",
        strip=True,
    )




def extract_pdf_text(content: bytes) -> str:
    """Extract PDF text with encryption and page-level error handling."""

    try:
        reader = PdfReader(BytesIO(content))

    except PdfReadError as error:
        raise ValueError(
            "Invalid or corrupted PDF file."
        ) from error

    except Exception as error:
        raise ValueError(
            "Unable to read PDF file."
        ) from error

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")

        except Exception as error:
            raise ValueError(
                "PDF is password-protected and could not be decrypted."
            ) from error

        if not decrypt_result:
            raise ValueError(
                "PDF is password-protected. A valid password is required."
            )

    total_pages = len(reader.pages)
    pages_to_process = min(total_pages, MAX_PDF_PAGES)

    pages = []

    for page_number in range(pages_to_process):
        try:
            page = reader.pages[page_number]
            text = page.extract_text()

        except Exception as error:
            raise ValueError(
                f"Unable to extract text from PDF page {page_number + 1}."
            ) from error

        if text:
            pages.append(text)

    extracted_text = "\n".join(pages).strip()

    if total_pages > MAX_PDF_PAGES:
        warning = (
            f"[PDF truncated: processed first {MAX_PDF_PAGES} "
            f"of {total_pages} pages.]"
        )

        if extracted_text:
            extracted_text = f"{extracted_text}\n\n{warning}"
        else:
            extracted_text = warning

    return extracted_text



def read_limited_response(response) -> bytes:
    """
    Read a response in chunks without exceeding the configured size limit.
    """

    content_length = response.headers.get("Content-Length")

    if content_length is not None:
        try:
            declared_size = int(content_length)
        except (TypeError, ValueError):
            raise ValueError("Invalid Content-Length header.")

        if declared_size < 0:
            raise ValueError("Invalid Content-Length header.")

        if declared_size > MAX_RESPONSE_BYTES:
            raise ValueError(
                "Response exceeds the maximum allowed size of 5 MB."
            )

    downloaded = bytearray()

    for chunk in response.iter_content(
        chunk_size=DOWNLOAD_CHUNK_SIZE
    ):
        if not chunk:
            continue

        if len(downloaded) + len(chunk) > MAX_RESPONSE_BYTES:
            raise ValueError(
                "Response exceeds the maximum allowed size of 5 MB."
            )

        downloaded.extend(chunk)

    return bytes(downloaded)


def fetch_safe_response(url: str):
    """
    Fetch a URL while validating every redirect destination.

    Response content is streamed and size-limited before being returned.
    """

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
            stream=True,
        )

        if response.status_code in REDIRECT_CODES:
            try:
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

            finally:
                response.close()

            continue

        try:
            response.raise_for_status()

            content = read_limited_response(response)

            return response, content

        finally:
            response.close()

    raise ValueError("Unable to retrieve URL safely.")


def retrieve_content(url: str) -> RetrievedContent:
    """Retrieve and extract content from an HTML page or PDF."""

    content_type = "unknown"

    try:
        response, content = fetch_safe_response(url)

        content_header = response.headers.get(
            "Content-Type", ""
        ).lower()

        is_pdf = (
            "application/pdf" in content_header
            or response.url.lower().split("?")[0].endswith(".pdf")
        )

        if is_pdf:
            content_type = "pdf"
            extracted_text = extract_pdf_text(content)

        else:
            content_type = "html"

            encoding = response.apparent_encoding or "utf-8"

            html = content.decode(
                encoding,
                errors="replace",
            )

            extracted_text = clean_html(html)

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
