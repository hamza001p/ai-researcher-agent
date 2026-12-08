
from app.schemas.source import SearchResult
from app.services.source_evaluator import evaluate_source


def create_source(url, title, content, score=0.85):
    return SearchResult(
        title=title,
        url=url,
        content=content,
        score=score,
    )


def test_known_academic_domain():
    source = create_source(
        "https://www.nature.com/articles/example",
        "AI Healthcare Research",
        "Research about artificial intelligence.",
    )

    result = evaluate_source(source)

    assert result.source_category == "academic_or_official_candidate"
    assert result.requires_manual_verification is True


def test_official_government_domain():
    source = create_source(
        "https://example.gov/research",
        "Education Research",
        "Information about education.",
    )

    result = evaluate_source(source)

    assert result.source_category == "academic_or_official_candidate"
    assert any(
        "government or international" in indicator
        for indicator in result.credibility_indicators
    )


def test_strong_research_title_indicator():
    source = create_source(
        "https://example.com/research",
        "A Systematic Review of AI in Healthcare",
        "This article discusses healthcare.",
    )

    result = evaluate_source(source)

    assert result.source_category == "research_candidate"


def test_generic_journal_word_is_not_enough():
    source = create_source(
        "https://example.com/article",
        "A Journal About AI in Healthcare",
        "General information.",
    )

    result = evaluate_source(source)

    assert result.source_category == "general_web"


def test_research_keyword_in_content_is_not_enough():
    source = create_source(
        "https://example.com/article",
        "AI in Healthcare",
        "This article mentions systematic review and clinical trials.",
    )

    result = evaluate_source(source)

    assert result.source_category == "general_web"


def test_general_web_source():
    source = create_source(
        "https://example.com/article",
        "AI in Healthcare",
        "An overview of AI applications.",
    )

    result = evaluate_source(source)

    assert result.source_category == "general_web"


def test_relevance_classification():
    source = create_source(
        "https://example.com/article",
        "AI Research",
        "Research content.",
        score=0.90,
    )

    result = evaluate_source(source)

    assert result.relevance_level == "high"


def test_source_is_not_automatically_verified():
    source = create_source(
        "https://www.nature.com/articles/example",
        "AI Research",
        "Research content.",
    )

    result = evaluate_source(source)

    assert result.verification_status == "not_verified"
    assert result.requires_manual_verification is True

def test_springer_domain_is_academic_candidate():
    source = create_source(
        "https://link.springer.com/article/example",
        "AI in Healthcare",
        "Research content.",
    )

    result = evaluate_source(source)

    assert result.source_category == "academic_or_official_candidate"
    assert result.verification_status == "not_verified"
    assert result.requires_manual_verification is True


def test_semantic_scholar_is_research_candidate():
    source = create_source(
        "https://www.semanticscholar.org/paper/example",
        "AI in Healthcare",
        "Research content.",
    )

    result = evaluate_source(source)

    assert result.source_category == "research_candidate"
    assert result.verification_status == "not_verified"
    assert result.requires_manual_verification is True


def test_semantic_scholar_subdomain_is_recognized():
    source = create_source(
        "https://api.semanticscholar.org/graph/v1/paper/example",
        "AI in Healthcare",
        "Research content.",
    )

    result = evaluate_source(source)

    assert result.source_category == "research_candidate"
