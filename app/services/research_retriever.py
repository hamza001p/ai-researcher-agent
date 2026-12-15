
from langchain_core.documents import Document

from app.services.vector_store import get_vector_store


VALID_SOURCE_CATEGORIES = {
    "academic_or_official_candidate",
    "research_candidate",
    "general_web",
}

VALID_VERIFICATION_STATUSES = {
    "metadata_matched",
    "metadata_mismatch",
    "not_found",
    "lookup_error",
}


def retrieve_relevant_chunks(
    query: str,
    k: int = 5,
    source_category: str | None = None,
    verification_status: str | None = None,
) -> list[tuple[Document, float]]:
    """
    Retrieve relevant research chunks using semantic similarity.

    Returns:
        A list of (Document, distance) tuples.
        Lower distance generally indicates greater similarity.
    """

    # Step 1: Validate query.
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 2: Validate Top-K.
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise ValueError("k must be an integer between 1 and 20.")

    # Step 3: Validate optional source category.
    if source_category is not None:
        if source_category not in VALID_SOURCE_CATEGORIES:
            raise ValueError("Invalid source category.")

    # Step 4: Validate optional verification status.
    if verification_status is not None:
        if verification_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError("Invalid verification status.")

    # Step 5: Build ChromaDB metadata filter.
    conditions = []

    if source_category is not None:
        conditions.append(
            {"source_category": source_category}
        )

    if verification_status is not None:
        conditions.append(
            {"verification_status": verification_status}
        )

    metadata_filter = None

    if len(conditions) == 1:
        metadata_filter = conditions[0]

    elif len(conditions) > 1:
        metadata_filter = {"$and": conditions}

    # Step 6: Retrieve semantically similar chunks.
    vector_store = get_vector_store()

    return vector_store.similarity_search_with_score(
        query=query.strip(),
        k=k,
        filter=metadata_filter,
    )
