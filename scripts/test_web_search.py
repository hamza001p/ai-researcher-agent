
from app.services.web_search import search_web
from app.services.source_evaluator import evaluate_source


def main():
    query = "Impact of Artificial Intelligence in Healthcare"

    print("\nSearching the web...\n")

    response = search_web(query, max_results=5)

    print("Query:", response.query)
    print("Total sources:", len(response.results))

    for index, source in enumerate(response.results, start=1):

        evaluation = evaluate_source(source)

        print(f"\n========== SOURCE {index} ==========")

        print("Title:", evaluation.title)
        print("Domain:", evaluation.domain)
        print("Relevance:", evaluation.relevance_level)
        print("Category:", evaluation.source_category)

        print("Credibility Indicators:")
        if evaluation.credibility_indicators:
            for indicator in evaluation.credibility_indicators:
                print("-", indicator)
        else:
            print("- No credibility indicators detected.")

        print("Verification:", evaluation.verification_status)
        print(
            "Manual Verification Required:",
            evaluation.requires_manual_verification
        )


if __name__ == "__main__":
    main()
