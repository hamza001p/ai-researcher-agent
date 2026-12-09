
from unittest.mock import Mock, patch


import requests
from pypdf.errors import PdfReadError

from app.services.content_retriever import (
    MAX_PDF_PAGES,
    MAX_RESPONSE_BYTES,
    clean_html,
    extract_pdf_text,
    retrieve_content,
)


def make_response(
    url="https://example.com/article",
    content_type="text/html",
    content=b"<html><body><p>Research content</p></body></html>",
    content_length=None,
):
    response = Mock()
    response.status_code = 200
    response.url = url
    response.headers = {"Content-Type": content_type}

    if content_length is not None:
        response.headers["Content-Length"] = str(content_length)

    response.iter_content.return_value = [content]
    response.apparent_encoding = "utf-8"
    response.raise_for_status.return_value = None

    return response


def test_clean_html_removes_unnecessary_elements():
    html = """
    <html>
        <body>
            <nav>Navigation</nav>
            <script>alert('test')</script>
            <main>
                <h1>Research Paper</h1>
                <p>Important research content.</p>
            </main>
            <footer>Footer</footer>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Research Paper" in result
    assert "Important research content." in result
    assert "Navigation" not in result
    assert "Footer" not in result
    assert "alert" not in result


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_text(mock_reader):
    mock_page_1 = Mock()
    mock_page_1.extract_text.return_value = "Research PDF content."

    mock_page_2 = Mock()
    mock_page_2.extract_text.return_value = "More research findings."

    mock_reader.return_value.pages = [
        mock_page_1,
        mock_page_2,
    ]

    result = extract_pdf_text(b"fake-pdf-content")

    assert "Research PDF content." in result
    assert "More research findings." in result


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_retrieve_html_success(mock_get, mock_safe_url):
    response = make_response()
    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/article"
    )

    assert result.retrieval_status == "success"
    assert result.content_type == "html"
    assert "Research content" in result.text

    mock_safe_url.assert_called_once_with(
        "https://example.com/article"
    )

    mock_get.assert_called_once()

    assert mock_get.call_args.kwargs["stream"] is True
    response.close.assert_called_once()


@patch("app.services.content_retriever.PdfReader")
@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_retrieve_pdf_success(mock_get, mock_safe_url, mock_reader):
    response = make_response(
        url="https://example.com/article.pdf",
        content_type="application/pdf",
        content=b"fake-pdf-content",
    )

    mock_get.return_value = response

    mock_page = Mock()
    mock_page.extract_text.return_value = "PDF research content."

    mock_reader.return_value.pages = [mock_page]

    result = retrieve_content(
        "https://example.com/article.pdf"
    )

    assert result.retrieval_status == "success"
    assert result.content_type == "pdf"
    assert "PDF research content." in result.text
    response.close.assert_called_once()


@patch("app.services.content_retriever.is_safe_url", return_value=False)
@patch("app.services.content_retriever.requests.get")
def test_unsafe_url_is_rejected(mock_get, mock_safe_url):
    result = retrieve_content(
        "http://127.0.0.1/admin"
    )

    assert result.retrieval_status == "failed"
    assert "security validation" in result.error_message.lower()

    mock_get.assert_not_called()


@patch(
    "app.services.content_retriever.is_safe_url",
    side_effect=[True, False],
)
@patch("app.services.content_retriever.requests.get")
def test_unsafe_redirect_is_rejected(mock_get, mock_safe_url):
    redirect_response = Mock()
    redirect_response.status_code = 302
    redirect_response.headers = {
        "Location": "http://127.0.0.1/admin"
    }

    mock_get.return_value = redirect_response

    result = retrieve_content(
        "https://example.com/article"
    )

    assert result.retrieval_status == "failed"
    assert mock_get.call_count == 1
    assert mock_safe_url.call_count == 2
    redirect_response.close.assert_called_once()


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_retrieve_content_request_failure(mock_get, mock_safe_url):
    mock_get.side_effect = requests.Timeout(
        "Connection timed out"
    )

    result = retrieve_content(
        "https://example.com/article"
    )

    assert result.retrieval_status == "failed"
    assert result.error_message is not None
    assert result.text == ""


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_retrieve_content_empty_html(mock_get, mock_safe_url):
    response = make_response(
        content=(
            b"<html><body>"
            b"<nav>Only navigation</nav>"
            b"</body></html>"
        )
    )

    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/empty"
    )

    assert result.retrieval_status == "failed"
    assert result.error_message is not None
    assert result.text == ""


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_rejects_response_using_content_length(mock_get, mock_safe_url):
    response = make_response(
        content_length=MAX_RESPONSE_BYTES + 1
    )

    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/large"
    )

    assert result.retrieval_status == "failed"
    assert "maximum allowed size" in result.error_message.lower()

    # Oversized declared response should not be downloaded.
    response.iter_content.assert_not_called()
    response.close.assert_called_once()


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_stops_download_when_stream_exceeds_limit(
    mock_get,
    mock_safe_url,
):
    response = make_response(
        content_length=None,
    )

    first_chunk = b"a" * MAX_RESPONSE_BYTES
    second_chunk = b"b"

    response.iter_content.return_value = iter([
        first_chunk,
        second_chunk,
    ])

    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/large"
    )

    assert result.retrieval_status == "failed"
    assert "maximum allowed size" in result.error_message.lower()
    response.close.assert_called_once()


@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_rejects_invalid_content_length(mock_get, mock_safe_url):
    response = make_response(
        content_length="invalid",
    )

    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/invalid-length"
    )

    assert result.retrieval_status == "failed"
    assert "invalid content-length" in result.error_message.lower()
    response.iter_content.assert_not_called()
    response.close.assert_called_once()


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_text_with_exact_page_limit(mock_reader):
    pages = []

    for index in range(MAX_PDF_PAGES):
        page = Mock()
        page.extract_text.return_value = f"Page {index + 1}"
        pages.append(page)

    mock_reader.return_value.pages = pages

    result = extract_pdf_text(b"fake-pdf-content")

    assert "Page 1" in result
    assert f"Page {MAX_PDF_PAGES}" in result
    assert "PDF truncated" not in result

    for page in pages:
        page.extract_text.assert_called_once()


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_text_truncates_excess_pages(mock_reader):
    pages = []

    for index in range(MAX_PDF_PAGES + 20):
        page = Mock()
        page.extract_text.return_value = f"Page {index + 1}"
        pages.append(page)

    mock_reader.return_value.pages = pages

    result = extract_pdf_text(b"fake-pdf-content")

    assert "Page 1" in result
    assert f"Page {MAX_PDF_PAGES}" in result
    assert f"Page {MAX_PDF_PAGES + 1}" not in result

    assert (
        f"processed first {MAX_PDF_PAGES} "
        f"of {MAX_PDF_PAGES + 20} pages"
    ) in result

    for page in pages[:MAX_PDF_PAGES]:
        page.extract_text.assert_called_once()

    for page in pages[MAX_PDF_PAGES:]:
        page.extract_text.assert_not_called()


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_text_with_empty_pdf(mock_reader):
    mock_reader.return_value.pages = []

    result = extract_pdf_text(b"fake-pdf-content")

    assert result == ""


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_text_page_failure(mock_reader):
    page = Mock()
    page.extract_text.side_effect = ValueError(
        "Unable to extract PDF page."
    )

    mock_reader.return_value.pages = [page]

    try:
        extract_pdf_text(b"fake-pdf-content")
        assert False, "Expected page extraction to fail."
    except ValueError as error:
        assert "Unable to extract text from PDF page 1" in str(error)

@patch("app.services.content_retriever.PdfReader")
def test_extract_corrupted_pdf(mock_reader):
    mock_reader.side_effect = PdfReadError(
        "Invalid PDF structure."
    )

    try:
        extract_pdf_text(b"corrupted-pdf")
        assert False, "Expected corrupted PDF to fail."
    except ValueError as error:
        assert "corrupted PDF" in str(error)


@patch("app.services.content_retriever.PdfReader")
def test_extract_password_protected_pdf(mock_reader):
    reader = Mock()
    reader.is_encrypted = True
    reader.decrypt.return_value = 0

    mock_reader.return_value = reader

    try:
        extract_pdf_text(b"encrypted-pdf")
        assert False, "Expected encrypted PDF to fail."
    except ValueError as error:
        assert "password-protected" in str(error)


@patch("app.services.content_retriever.PdfReader")
def test_extract_pdf_page_failure(mock_reader):
    reader = Mock()
    reader.is_encrypted = False

    page = Mock()
    page.extract_text.side_effect = ValueError(
        "Invalid page structure."
    )

    reader.pages = [page]
    mock_reader.return_value = reader

    try:
        extract_pdf_text(b"fake-pdf-content")
        assert False, "Expected page extraction to fail."
    except ValueError as error:
        assert "page 1" in str(error).lower()


@patch("app.services.content_retriever.PdfReader")
@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_image_only_pdf_returns_failed_retrieval(
    mock_get,
    mock_safe_url,
    mock_reader,
):
    response = make_response(
        url="https://example.com/scanned.pdf",
        content_type="application/pdf",
        content=b"fake-pdf-content",
    )

    mock_get.return_value = response

    reader = Mock()
    reader.is_encrypted = False
    page = Mock()
    page.extract_text.return_value = None

    reader.pages = [page]

    mock_reader.return_value = reader

    result = retrieve_content(
        "https://example.com/scanned.pdf"
    )

    assert result.retrieval_status == "failed"
    assert result.content_type == "pdf"
    assert "no readable text" in result.error_message.lower()
    assert result.text == ""

def test_clean_html_removes_cookie_and_advertisement_content():
    html = """
    <html>
        <body>
            <div class="cookie-banner">
                Accept all cookies
            </div>

            <div id="advertisement">
                Buy this product now
            </div>

            <main>
                <h1>Research Paper</h1>
                <p>Important research methodology.</p>
            </main>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Research Paper" in result
    assert "Important research methodology" in result
    assert "Accept all cookies" not in result
    assert "Buy this product now" not in result


def test_clean_html_removes_hidden_content():
    html = """
    <html>
        <body>
            <main>
                <p>Visible research content.</p>

                <div hidden>
                    Hidden content.
                </div>

                <div aria-hidden="true">
                    Screen reader hidden content.
                </div>

                <div style="display: none;">
                    Invisible advertisement.
                </div>
            </main>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Visible research content" in result
    assert "Hidden content" not in result
    assert "Screen reader hidden content" not in result
    assert "Invisible advertisement" not in result


def test_clean_html_preserves_main_article_content():
    html = """
    <html>
        <body>
            <nav>Website navigation</nav>

            <main>
                <article>
                    <h1>AI Research Study</h1>
                    <h2>Methodology</h2>
                    <p>
                        Researchers conducted a controlled experiment
                        with participants across multiple institutions.
                    </p>
                </article>
            </main>

            <footer>Website footer</footer>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "AI Research Study" in result
    assert "Methodology" in result
    assert "controlled experiment" in result
    assert "Website navigation" not in result
    assert "Website footer" not in result


def test_clean_html_prefers_article_over_main():
    html = """
    <html>
        <body>
            <main>
                <p>Main page introduction.</p>

                <article>
                    <h1>Research Article</h1>
                    <p>Detailed research methodology and findings.</p>
                </article>

                <p>Unrelated main content.</p>
            </main>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Research Article" in result
    assert "Detailed research methodology" in result
    assert "Main page introduction" not in result
    assert "Unrelated main content" not in result


def test_clean_html_prefers_main_when_article_is_missing():
    html = """
    <html>
        <body>
            <div>Unrelated sidebar content.</div>

            <main>
                <h1>Main Research Study</h1>
                <p>Important research findings.</p>
            </main>

            <div>Unrelated footer content.</div>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Main Research Study" in result
    assert "Important research findings" in result
    assert "Unrelated sidebar content" not in result
    assert "Unrelated footer content" not in result


def test_clean_html_falls_back_to_body():
    html = """
    <html>
        <body>
            <h1>Research Report</h1>
            <p>Research methodology and results.</p>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Research Report" in result
    assert "Research methodology and results" in result


def test_clean_html_selects_largest_article():
    html = """
    <html>
        <body>
            <article>
                <p>Short announcement.</p>
            </article>

            <article>
                <h1>Complete Research Study</h1>
                <p>Research methodology and detailed findings.</p>
                <p>Additional experimental results and limitations.</p>
            </article>
        </body>
    </html>
    """

    result = clean_html(html)

    assert "Complete Research Study" in result
    assert "detailed findings" in result
    assert "Short announcement" not in result
