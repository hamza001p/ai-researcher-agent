
from langchain_core.documents import Document

from app.schemas.citation import ResearchCitation
from app.schemas.evidence_mapping import EvidenceSourceMapping
from app.schemas.source import PublicationAuthor
from app.services.vector_store import _generate_chunk_ids


def map_evidence_to_sources(
    retrieved_chunks: list[tuple[Document, float]],
) -> list[EvidenceSourceMapping]:
    """
    Map retrieved evidence chunks to their original research sources.

    Reuses deterministic chunk IDs and preserved bibliographic metadata.
    """

    if not isinstance(retrieved_chunks, list):
        raise ValueError(
            "Retrieved chunks must be a list."
        )

    documents = []

    for item in retrieved_chunks:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], Document)
        ):
            raise ValueError(
                "Each retrieved chunk must contain a Document and its score."
            )

        documents.append(item[0])

    if not documents:
        return []

    evidence_ids = _generate_chunk_ids(documents)

    mappings = []

    for evidence_id, document in zip(
        evidence_ids,
        documents,
        strict=True,
    ):
        metadata = document.metadata

        title = metadata.get("title")
        source_url = metadata.get("source_url")

        if not title or not source_url:
            raise ValueError(
                "Evidence source must contain a title and source URL."
            )

        authors = [
            PublicationAuthor.model_validate(author)
            for author in metadata.get("authors", [])
        ]

        citation = ResearchCitation(
            authors=authors,
            publication_year=metadata.get("publication_year"),
            article_title=title,
            publication_name=metadata.get("publication_name"),
            publisher=metadata.get("publisher"),
            volume=metadata.get("volume"),
            issue=metadata.get("issue"),
            page=metadata.get("page"),
            doi=metadata.get("doi"),
            url=source_url,
        )

        mappings.append(
            EvidenceSourceMapping(
                evidence_id=evidence_id,
                source_title=title,
                source_url=source_url,
                citation=citation,
            )
        )

    return mappings
