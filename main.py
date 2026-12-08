
from app.services.research_planner import generate_research_plan
from app.services.research_search import search_research_plan
from app.services.source_ranker import rank_sources


def display_research_plan(research_plan):
    """Display the generated research plan."""

    print("\n========== RESEARCH PLAN ==========\n")

    print("Topic:")
    print(research_plan.topic)

    print("\nResearch Type:")
    print(research_plan.research_type.value)

    print("\nTopic Summary:")
    print(research_plan.topic_summary)

    print("\nResearch Objectives:")
    for index, objective in enumerate(
        research_plan.research_objectives, start=1
    ):
        print(f"{index}. {objective}")

    print("\nResearch Questions:")
    for index, question in enumerate(
        research_plan.research_questions, start=1
    ):
        print(f"{index}. {question}")

    print("\nResearch Scope:")
    print(research_plan.research_scope)

    print("\nMethodology:")
    print(research_plan.methodology)

    print("\nPotential Challenges:")
    for index, challenge in enumerate(
        research_plan.potential_challenges, start=1
    ):
        print(f"{index}. {challenge}")

    print("\nKeywords:")
    print(", ".join(research_plan.keywords))


def display_quality_assessment(quality_assessment):
    """Display the preliminary research quality assessment."""

    print("\n--- RESEARCH QUALITY ASSESSMENT ---")

    if quality_assessment is None:
        print("Status: Not assessed")
        print("Reason: Quality assessment is unavailable.")
        print("Manual Review Required: True")
        return

    print("Assessment Status:", quality_assessment.assessment_status)

    print("\nQuality Dimensions:")
    print(
        "Methodology Quality:",
        quality_assessment.methodology_quality,
    )
    print(
        "Evidence Quality:",
        quality_assessment.evidence_quality,
    )
    print(
        "Research Design:",
        quality_assessment.research_design,
    )

    print("\nLimitations Assessment:")
    print(quality_assessment.limitations_assessment)

    print("\nOverall Quality:")
    print(quality_assessment.overall_quality)

    print("Confidence Level:", quality_assessment.confidence_level)

    print("\nAssessment Reason:")
    print(quality_assessment.assessment_reason)

    print(
        "Manual Review Required:",
        quality_assessment.requires_manual_review,
    )

    print(
        "\nNote: This is a preliminary AI-generated assessment, "
        "not final scientific validation."
    )


def display_manual_review_warnings(ranked_item):
    """Explain why a source requires manual review."""

    item = ranked_item.research_source
    reasons = []

    if item.verification.verification_status != "metadata_matched":
        reasons.append(
            "Publication metadata could not be confirmed through Crossref."
        )

    if item.evaluation.requires_manual_verification:
        reasons.append(
            "Source credibility requires independent verification."
        )

    quality_assessment = item.quality_assessment

    if quality_assessment is None:
        reasons.append(
            "Research quality has not been assessed."
        )
    elif quality_assessment.overall_quality == "insufficient_evidence":
        reasons.append(
            "Available content is insufficient to judge research quality."
        )
    elif quality_assessment.overall_quality == "weak":
        reasons.append(
            "The preliminary assessment identified research weaknesses."
        )

    if (
        quality_assessment is not None
        and quality_assessment.requires_manual_review
        and quality_assessment.overall_quality
        not in ("weak", "insufficient_evidence")
    ):
        reasons.append(
            "AI-generated quality assessment requires human review."
        )

    if ranked_item.requires_manual_review:
        print("\n--- MANUAL REVIEW REQUIRED ---")

        for reason in reasons:
            print("WARNING:", reason)


def display_ranked_sources(ranked_sources):
    """Display research sources according to their ranking."""

    print("\n========== RANKED RESEARCH SOURCES ==========\n")

    print("Total unique sources:", len(ranked_sources))

    if not ranked_sources:
        print("\nNo research sources were found.")
        return

    for index, ranked_item in enumerate(
        ranked_sources, start=1
    ):

        item = ranked_item.research_source

        source = item.source
        evaluation = item.evaluation
        verification = item.verification

        print(f"\n--------------- RANK {index} ---------------")

        # Ranking information
        print("\n--- SOURCE RANKING ---")
        print("Ranking Score:", ranked_item.ranking_score, "/ 100")
        print("Priority:", ranked_item.ranking_label)

        print("\nRanking Breakdown:")
        for factor, points in ranked_item.ranking_breakdown.items():
            print(f"{factor}: {points}")

        print(
            "Manual Review Required:",
            ranked_item.requires_manual_review,
        )

        # Original source information
        print("\n--- SOURCE INFORMATION ---")
        print("Title:", source.title)
        print("URL:", source.url)
        print("Search Query:", item.search_query)
        print("Relevance Score:", source.score)

        # Source evaluation
        print("\n--- SOURCE EVALUATION ---")
        print("Relevance Level:", evaluation.relevance_level)
        print("Source Category:", evaluation.source_category)

        print("\nCredibility Indicators:")

        if evaluation.credibility_indicators:
            for indicator in evaluation.credibility_indicators:
                print("-", indicator)
        else:
            print("- No credibility indicators detected.")

        print(
            "Evaluation Status:",
            evaluation.verification_status,
        )
        print(
            "Manual Verification Required:",
            evaluation.requires_manual_verification,
        )

        # Crossref verification
        print("\n--- CROSSREF VERIFICATION ---")
        print("Status:", verification.verification_status)
        print("Method:", verification.verification_method)
        print("DOI:", verification.doi)
        print("Matched Title:", verification.matched_title)
        print("Publication:", verification.publication_name)
        print("Publisher:", verification.publisher)
        print("Publication Year:", verification.publication_year)
        print("Title Match Score:", verification.title_match_score)
        print("Verification Note:", verification.verification_note)

        # Research quality assessment
        display_quality_assessment(item.quality_assessment)

        # Manual review explanation
        display_manual_review_warnings(ranked_item)


def main():
    print("\n===================================")
    print("       AI RESEARCHER AGENT")
    print("===================================\n")

    research_topic = input(
        "Enter your research topic: "
    ).strip()

    if not research_topic:
        print("\nError: Research topic cannot be empty.")
        return

    try:
        # PHASE 1: Generate research plan
        print("\n[1/4] Generating research plan...\n")

        research_plan = generate_research_plan(
            research_topic
        )

        display_research_plan(research_plan)

        # PHASE 2: Search and verify sources
        print(
            "\n[2/4] Searching and verifying research sources...\n"
        )

        sources = search_research_plan(
            research_plan,
            max_results_per_query=3,
            max_queries=7,
        )

        # PHASE 3: Rank sources
        print("\n[3/4] Ranking research sources...\n")

        ranked_sources = rank_sources(sources)

        # PHASE 4: Display ranked sources
        print("\n[4/4] Displaying ranked research sources...\n")

        display_ranked_sources(ranked_sources)

        print("\n===================================")
        print("       RESEARCH COLLECTION COMPLETE")
        print("===================================")

    except ValueError as error:
        print(f"\nInput/Validation Error: {error}")

    except Exception as error:
        print(f"\nResearch Workflow Failed: {error}")


if __name__ == "__main__":
    main()
