
from app.schemas.source import (
    SearchResult,
    SourceEvaluation,
    SourceVerification,
    ResearchSourceResult,
)
from app.schemas.content import RetrievedContent
from app.schemas.research_quality import ResearchQualityAssessment

from app.services.research_quality_evaluator import (
    has_sufficient_research_content,
    evaluate_research_quality,
    get_content_for_assessment,
)


def create_research_source(content):
    return ResearchSourceResult(
        search_query="AI in healthcare",
        source=SearchResult(
            title="AI in Healthcare Research",
            url="https://example.com/research",
            content=content,
            score=0.90,
        ),
        evaluation=SourceEvaluation(
            title="AI in Healthcare Research",
            domain="example.com",
            relevance_level="high",
            source_category="research_candidate",
            credibility_indicators=[],
            verification_status="not_verified",
            requires_manual_verification=True,
        ),
        verification=SourceVerification(
            verification_status="not_found",
            verification_method="crossref",
            verification_note="No matching metadata found.",
        ),
    )


def create_sufficient_content():
    return (
        "The research methodology used a cohort study. "
        "Participants were selected for data collection. "
        "The results were analyzed and research limitations "
        "were discussed. "
    ) * 15


def test_short_content_is_insufficient():
    content = (
        "This research explores artificial intelligence "
        "applications in healthcare."
    )

    assert has_sufficient_research_content(content) is False


def test_content_without_research_indicators_is_insufficient():
    content = "General information about healthcare. " * 50

    assert has_sufficient_research_content(content) is False


def test_content_with_enough_indicators_passes_screening():
    content = create_sufficient_content()

    assert has_sufficient_research_content(content) is True


def test_insufficient_content_does_not_call_llm(monkeypatch):
    research_source = create_research_source(
        "A short description of AI in healthcare."
    )

    def fake_get_llm():
        raise AssertionError(
            "LLM should not be called for insufficient content."
        )

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.get_llm",
        fake_get_llm,
    )

    result = evaluate_research_quality(research_source)

    assert result.assessment_status == "insufficient_evidence"
    assert result.overall_quality == "insufficient_evidence"
    assert result.confidence_level == "not_assessed"
    assert result.requires_manual_review is True




def test_successful_retrieval_uses_retrieved_content(monkeypatch):
    research_source = create_research_source(
        "Short Tavily search snippet."
    )

    retrieved_text = create_sufficient_content()

    research_source.retrieved_content = RetrievedContent(
        url="https://example.com/research",
        content_type="html",
        text=retrieved_text,
        retrieval_status="success",
    )

    captured = {}

    class FakeChain:
        def __or__(self, component):
            return self

        def invoke(self, inputs):
            captured.update(inputs)

            return ResearchQualityAssessment(
                methodology_quality="strong",
                evidence_quality="strong",
                research_design="moderate",
                limitations_assessment=(
                    "The research limitations are clearly discussed."
                ),
                overall_quality="strong",
                confidence_level="high",
                assessment_status="completed",
                assessment_reason=(
                    "The retrieved content provides sufficient "
                    "research information."
                ),
                requires_manual_review=False,
            )

    class FakePrompt:
        def __or__(self, llm):
            return FakeChain()

    class FakeParser:
        def get_format_instructions(self):
            return "Return a structured research assessment."

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.prompt",
        FakePrompt(),
    )

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.get_llm",
        lambda: object(),
    )

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.parser",
        FakeParser(),
    )

    result = evaluate_research_quality(research_source)

    assert captured["content"] == retrieved_text.strip()
    assert captured["content"] != research_source.source.content
    assert captured["title"] == research_source.source.title
    assert result.assessment_status == "completed"
    assert result.requires_manual_review is True


def test_failed_retrieval_does_not_call_llm(monkeypatch):
    research_source = create_research_source(
        create_sufficient_content()
    )

    research_source.retrieved_content = RetrievedContent.failed(
        url="https://example.com/research",
        error_message="Connection timeout.",
    )

    def fake_get_llm():
        raise AssertionError(
            "LLM must not run after retrieval failure."
        )

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.get_llm",
        fake_get_llm,
    )

    result = evaluate_research_quality(research_source)

    assert result.assessment_status == "insufficient_evidence"
    assert result.overall_quality == "insufficient_evidence"
    assert result.confidence_level == "not_assessed"
    assert result.requires_manual_review is True


def test_insufficient_retrieved_content_does_not_fallback_to_snippet(
    monkeypatch,
):
    research_source = create_research_source(
        create_sufficient_content()
    )

    research_source.retrieved_content = RetrievedContent(
        url="https://example.com/research",
        content_type="html",
        text="Only a short extracted paragraph.",
        retrieval_status="success",
    )

    def fake_get_llm():
        raise AssertionError(
            "LLM must not run for insufficient retrieved content."
        )

    monkeypatch.setattr(
        "app.services.research_quality_evaluator.get_llm",
        fake_get_llm,
    )

    result = evaluate_research_quality(research_source)

    assert result.assessment_status == "insufficient_evidence"
    assert result.overall_quality == "insufficient_evidence"
    assert result.requires_manual_review is True

def test_exact_minimum_content_length_passes():
    content = "methodology research design participants "
    content += "x" * (1200 - len(content))

    assert len(content) == 1200
    assert has_sufficient_research_content(content) is True


def test_content_below_minimum_length_fails():
    content = "methodology research design participants"
    content += " " * (1199 - len(content))

    assert len(content) == 1199
    assert has_sufficient_research_content(content) is False


def test_two_research_indicators_are_insufficient():
    content = "methodology research design "
    content += "x" * (1200 - len(content))

    assert len(content) == 1200
    assert has_sufficient_research_content(content) is False


def test_original_content_is_used_when_retrieval_not_attempted():
    research_source = create_research_source(
        "Original source content."
    )

    content, error = get_content_for_assessment(research_source)

    assert content == "Original source content."
    assert error is None
