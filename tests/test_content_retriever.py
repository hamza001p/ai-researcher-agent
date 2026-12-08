
from unittest.mock import Mock, patch

import requests

from app.services.content_retriever import (
    clean_html,
    extract_pdf_text,
    retrieve_content,
)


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
    response = Mock()
    response.status_code = 200
    response.url = "https://example.com/article"
    response.headers = {"Content-Type": "text/html"}
    response.text = (
        "<html><body>"
        "<p>Research content</p>"
        "</body></html>"
    )
    response.apparent_encoding = "utf-8"
    response.raise_for_status.return_value = None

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


@patch("app.services.content_retriever.PdfReader")
@patch("app.services.content_retriever.is_safe_url", return_value=True)
@patch("app.services.content_retriever.requests.get")
def test_retrieve_pdf_success(mock_get, mock_safe_url, mock_reader):
    response = Mock()
    response.status_code = 200
    response.url = "https://example.com/article.pdf"
    response.headers = {"Content-Type": "application/pdf"}
    response.content = b"fake-pdf-content"
    response.raise_for_status.return_value = None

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
    response = Mock()
    response.status_code = 200
    response.url = "https://example.com/empty"
    response.headers = {"Content-Type": "text/html"}
    response.text = (
        "<html><body>"
        "<nav>Only navigation</nav>"
        "</body></html>"
    )
    response.apparent_encoding = "utf-8"
    response.raise_for_status.return_value = None

    mock_get.return_value = response

    result = retrieve_content(
        "https://example.com/empty"
    )

    assert result.retrieval_status == "failed"
    assert result.error_message is not None
    assert result.text == ""
