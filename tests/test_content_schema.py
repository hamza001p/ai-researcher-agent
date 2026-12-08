
import pytest
from pydantic import ValidationError

from app.schemas.content import RetrievedContent


def test_successful_html_content():
    result = RetrievedContent(
        url="https://example.com/article",
        content_type="html",
        text="Research article content.",
        retrieval_status="success",
    )

    assert result.retrieval_status == "success"
    assert result.content_type == "html"
    assert result.text == "Research article content."
    assert result.error_message is None


def test_successful_pdf_content():
    result = RetrievedContent(
        url="https://example.com/article.pdf",
        content_type="pdf",
        text="Extracted PDF content.",
        retrieval_status="success",
    )

    assert result.content_type == "pdf"
    assert result.text == "Extracted PDF content."


def test_failed_retrieval():
    result = RetrievedContent.failed(
        url="https://example.com/article",
        error_message="Connection timeout.",
        content_type="html",
    )

    assert result.retrieval_status == "failed"
    assert result.text == ""
    assert result.error_message == "Connection timeout."


def test_invalid_content_type():
    with pytest.raises(ValidationError):
        RetrievedContent(
            url="https://example.com/article",
            content_type="word",
            text="Some content.",
            retrieval_status="success",
        )


def test_failed_retrieval_requires_error_message():
    with pytest.raises(ValidationError):
        RetrievedContent(
            url="https://example.com/article",
            content_type="html",
            text="",
            retrieval_status="failed",
        )
