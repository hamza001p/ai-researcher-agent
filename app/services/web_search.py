
import os

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

from app.schemas.source import WebSearchResponse


load_dotenv()


def search_web(
    query: str,
    max_results: int = 5
) -> WebSearchResponse:
    """
    Search the web using Tavily and validate results.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    if not os.getenv("TAVILY_API_KEY"):
        raise ValueError("TAVILY_API_KEY is missing from .env.")

    search_tool = TavilySearch(
        max_results=max_results,
        topic="general",
        search_depth="basic",
        include_answer=False,
        include_raw_content=False,
    )

    raw_results = search_tool.invoke(
        {"query": query.strip()}
    )

    # Validate Tavily response using Pydantic
    validated_results = WebSearchResponse(
        query=raw_results["query"],
        results=raw_results["results"],
    )

    return validated_results
