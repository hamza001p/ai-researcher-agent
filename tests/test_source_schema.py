
import pytest
from pydantic import ValidationError

from app.schemas.source import SearchResult, WebSearchResponse


def create_valid_source():
    return {
        "title": "AI in Healthcare",
        "url": "https://example.com/research",
        "content": "AI is transforming healthcare.",
        "score": 0.85,
    }


def test_valid_search_result():
    result = SearchResult(**create_valid_source())

    assert result.title == "AI in Healthcare"


def test_invalid_url():
    data = create_valid_source()
    data["url"] = "not-a-valid-url"

    with pytest.raises(ValidationError):
        SearchResult(**data)


def test_score_out_of_range():
    data = create_valid_source()
    data["score"] = 1.5

    with pytest.raises(ValidationError):
        SearchResult(**data)


def test_extra_field_is_ignored():
    data = create_valid_source()
    data["extra_info"] = "Unnecessary information"

    result = SearchResult(**data)

    assert not hasattr(result, "extra_info")


def test_web_search_response():
    response = WebSearchResponse(
        query="AI in Healthcare",
        results=[create_valid_source()],
    )

    assert len(response.results) == 1
    assert isinstance(response.results[0], SearchResult)
