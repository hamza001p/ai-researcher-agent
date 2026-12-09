
import pytest

from app.schemas.research import ResearchPlan, ResearchType
from app.schemas.content import RetrievedContent
from app.schemas.source import (
    SearchResult,
    WebSearchResponse,
    SourceVerification,
    SourceEvaluation,
    ResearchSourceResult,
)

from app.services.research_search import (
    generate_search_queries,
    search_research_plan,
    search_and_rank_research_plan,
)


def create_research_plan():
    return ResearchPlan(
        topic="Impact of Artificial Intelligence in Healthcare",
        research_type=ResearchType.MIXED_METHODS,
        topic_summary="Study of AI in healthcare.",
        research_objectives=[
            "Study AI applications.",
            "Analyze benefits.",
            "Identify challenges.",
            "Evaluate adoption.",
        ],
        research_questions=[
            "How is AI used in medical diagnosis?",
            "What are the benefits of AI in healthcare?",
            "What are the challenges of AI adoption?",
            "How does AI affect patient outcomes?",
            "What are the ethical concerns of AI in healthcare?",
        ],
        research_scope="General healthcare applications.",
        methodology="Mixed methods research.",
        potential_challenges=[
            "Data privacy",
            "Bias",
            "Implementation cost",
        ],
        keywords=[
            "Artificial Intelligence",
            "Healthcare",
            "Machine Learning",
            "Medical Diagnosis",
        ],
    )


def create_search_result(url, score=0.90):
    return SearchResult(
        title="AI in Healthcare Research",
        url=url,
        content="Research about artificial intelligence in healthcare.",
        score=score,
    )


def create_verification(
    status="metadata_matched",
    doi="10.1234/example",
    title_match_score=1.0,
):
    return SourceVerification(
        verification_status=status,
        verification_method="crossref",
        doi=doi,
        matched_title="AI in Healthcare Research",
        publication_name="Example Journal",
        publisher="Example Publisher",
        publication_year=2025,
        title_match_score=title_match_score,
        verification_note="Test verification result.",
    )


def test_generate_search_queries():
    plan = create_research_plan()

    queries = generate_search_queries(plan)

    assert len(queries) == 7
    assert plan.topic in queries[0]


def test_max_queries_limit():
    plan = create_research_plan()

    queries = generate_search_queries(
        plan,
        max_queries=2,
    )

    assert len(queries) == 2


def test_invalid_max_queries():
    plan = create_research_plan()

    with pytest.raises(ValueError):
        generate_search_queries(plan, max_queries=0)


def test_search_research_plan(monkeypatch):
    plan = create_research_plan()

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=[
                create_search_result(
                    "https://example.com/research"
                )
            ],
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    results = search_research_plan(
        plan,
        max_results_per_query=3,
        max_queries=5,
    )

    assert len(results) == 1
    assert results[0].evaluation.relevance_level == "high"
    assert results[0].evaluation.verification_status == "not_verified"


def test_duplicate_doi_prefers_publisher_over_researchgate(
    monkeypatch,
):
    plan = create_research_plan()

    publisher_result = create_search_result(
        "https://publisher.com/article",
        score=0.85,
    )

    researchgate_result = create_search_result(
        "https://www.researchgate.net/publication/123",
        score=0.95,
    )

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=[
                researchgate_result,
                publisher_result,
            ],
        )

    def fake_verify_source(source):
        return create_verification(
            doi="10.1234/shared-paper"
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.verify_source",
        fake_verify_source,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 1
    assert "publisher.com" in str(results[0].source.url)


def test_different_dois_are_not_removed(monkeypatch):
    plan = create_research_plan()

    sources = [
        create_search_result("https://publisher.com/paper-1"),
        create_search_result("https://publisher.com/paper-2"),
    ]

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=sources,
        )

    def fake_verify_source(source):
        if "paper-1" in str(source.url):
            return create_verification(doi="10.1234/paper-1")

        return create_verification(doi="10.1234/paper-2")

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.verify_source",
        fake_verify_source,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 2


def test_unmatched_doi_does_not_remove_sources(monkeypatch):
    plan = create_research_plan()

    sources = [
        create_search_result("https://example.com/paper-1"),
        create_search_result("https://example.com/paper-2"),
    ]

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=sources,
        )

    def fake_verify_source(source):
        return create_verification(
            status="not_found",
            doi="10.1234/candidate-doi",
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.verify_source",
        fake_verify_source,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 2
    assert results[0].quality_assessment is not None

    assert (
        results[0].quality_assessment.assessment_status
        == "insufficient_evidence"
    )

    assert (
        results[0].quality_assessment.requires_manual_review
        is True
    )


def test_search_research_plan_retrieves_full_content(monkeypatch):
    plan = create_research_plan()

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=[
                create_search_result(
                    "https://example.com/research"
                )
            ],
        )

    retrieved_text = (
        "Research methodology, research design, participants, "
        "sample size, data collection, data analysis, findings, "
        "results, limitations. " * 20
    )

    def fake_retrieve_content(url):
        return RetrievedContent(
            url=url,
            content_type="html",
            text=retrieved_text,
            retrieval_status="success",
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.retrieve_content",
        fake_retrieve_content,
    )

    monkeypatch.setattr(
        "app.services.research_search.evaluate_research_quality",
        lambda research_source: None,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 1
    assert results[0].retrieved_content is not None
    assert results[0].retrieved_content.retrieval_status == "success"
    assert results[0].retrieved_content.text == retrieved_text.strip()


def test_search_research_plan_handles_retrieval_failure(monkeypatch):
    plan = create_research_plan()

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=[
                create_search_result(
                    "https://example.com/research"
                )
            ],
        )

    def fake_retrieve_content(url):
        return RetrievedContent.failed(
            url=url,
            error_message="Connection timeout.",
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.retrieve_content",
        fake_retrieve_content,
    )

    monkeypatch.setattr(
        "app.services.research_search.evaluate_research_quality",
        lambda research_source: None,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 1
    assert results[0].retrieved_content is not None
    assert results[0].retrieved_content.retrieval_status == "failed"
    assert results[0].retrieved_content.error_message == "Connection timeout."


def test_search_research_plan_retrieves_only_unique_publications(
    monkeypatch,
):
    plan = create_research_plan()

    sources = [
        create_search_result("https://publisher.com/paper"),
        create_search_result(
            "https://www.researchgate.net/publication/123"
        ),
    ]

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=sources,
        )

    def fake_verify_source(source):
        return create_verification(
            doi="10.1234/shared-paper"
        )

    retrieved_urls = []

    def fake_retrieve_content(url):
        retrieved_urls.append(str(url))

        return RetrievedContent(
            url=url,
            content_type="html",
            text="Research content.",
            retrieval_status="success",
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.verify_source",
        fake_verify_source,
    )

    monkeypatch.setattr(
        "app.services.research_search.retrieve_content",
        fake_retrieve_content,
    )

    monkeypatch.setattr(
        "app.services.research_search.evaluate_research_quality",
        lambda research_source: None,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
    )

    assert len(results) == 1
    assert len(retrieved_urls) == 1

def test_search_research_plan_respects_max_sources(monkeypatch):
    plan = create_research_plan()

    sources = [
        create_search_result(
            f"https://example.com/paper-{index}"
        )
        for index in range(5)
    ]

    def fake_search_web(query, max_results=3):
        return WebSearchResponse(
            query=query,
            results=sources,
        )

    retrieved_urls = []

    def fake_retrieve_content(url):
        retrieved_urls.append(url)

        return RetrievedContent(
            url=url,
            content_type="html",
            text="Research content.",
            retrieval_status="success",
        )

    monkeypatch.setattr(
        "app.services.research_search.search_web",
        fake_search_web,
    )

    monkeypatch.setattr(
        "app.services.research_search.retrieve_content",
        fake_retrieve_content,
    )

    monkeypatch.setattr(
        "app.services.research_search.evaluate_research_quality",
        lambda research_source: None,
    )

    results = search_research_plan(
        plan,
        max_queries=1,
        max_sources=2,
    )

    assert len(results) == 2
    assert len(retrieved_urls) == 2


def test_search_research_plan_rejects_invalid_max_sources():
    plan = create_research_plan()

    with pytest.raises(ValueError):
        search_research_plan(
            plan,
            max_sources=0,
        )

def test_search_and_rank_research_plan_returns_ranked_sources(
    monkeypatch,
):
    plan = create_research_plan()

    def fake_search_research_plan(**kwargs):
        sources = []

        for score in [0.30, 0.90]:
            source = create_search_result(
                f"https://example.com/paper-{score}",
                score=score,
            )

            sources.append(
                ResearchSourceResult(
                    search_query="AI healthcare",
                    source=source,
                    evaluation=SourceEvaluation(
                        title=source.title,
                        domain="example.com",
                        relevance_level="high",
                        source_category="general_web",
                        credibility_indicators=[],
                        verification_status="not_verified",
                        requires_manual_verification=True,
                    ),
                    verification=SourceVerification(
                        verification_status="not_found",
                        verification_method="crossref",
                        verification_note="No metadata match.",
                    ),
                )
            )

        return sources

    monkeypatch.setattr(
        "app.services.research_search.search_research_plan",
        fake_search_research_plan,
    )

    results = search_and_rank_research_plan(plan)

    assert len(results) == 2

    assert results[0].ranking_score > results[1].ranking_score

    assert results[0].research_source.source.score == 0.90

    assert results[0].requires_manual_review is True
