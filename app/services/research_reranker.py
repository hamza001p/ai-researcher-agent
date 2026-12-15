
import os
from functools import lru_cache

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """
    Load and cache the Cross-Encoder model.
    """

    model_name = os.getenv(
        "CROSS_ENCODER_MODEL",
        DEFAULT_RERANKER_MODEL,
    )

    return CrossEncoder(model_name)


def rerank_research_chunks(
    query: str,
    retrieved_chunks: list[tuple[Document, float]],
    top_n: int = 5,
) -> list[tuple[Document, float]]:
    """
    Rerank retrieved research chunks using a Cross-Encoder.

    Args:
        query: Research question.
        retrieved_chunks: Documents returned by semantic retrieval.
        top_n: Maximum number of results to return.

    Returns:
        Documents sorted by Cross-Encoder score in descending order.
        Each result contains (Document, reranking_score).
    """

    # Step 1: Validate query.
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 2: Validate retrieved chunks.
    if not isinstance(retrieved_chunks, list):
        raise ValueError("Retrieved chunks must be a list.")

    for item in retrieved_chunks:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], Document)
        ):
            raise ValueError(
                "Each result must contain a Document and its retrieval score."
            )

    # Step 3: Validate Top-N.
    if (
        isinstance(top_n, bool)
        or not isinstance(top_n, int)
        or top_n < 1
    ):
        raise ValueError("top_n must be a positive integer.")

    # Step 4: Handle empty results.
    if not retrieved_chunks:
        return []

    # Step 5: Prepare query-document pairs.
    pairs = [
        (query.strip(), document.page_content)
        for document, _ in retrieved_chunks
    ]

    # Step 6: Calculate Cross-Encoder scores.
    reranker = get_reranker()

    scores = reranker.predict(
        pairs,
        show_progress_bar=False,
    )

    # Step 7: Combine documents with reranking scores.
    ranked_results = [
        (document, float(score))
        for (document, _), score in zip(
            retrieved_chunks,
            scores,
            strict=True,
        )
    ]

    # Step 8: Sort by highest relevance score.
    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    # Step 9: Return Top-N results.
    return ranked_results[:top_n]
