
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas.source import ResearchSourceResult


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def chunk_research_source(
    research_source: ResearchSourceResult,
) -> list[Document]:
    """
    Split retrieved research content into smaller documents.

    Each chunk preserves useful source and bibliographic metadata.
    """

    retrieved_content = research_source.retrieved_content

    if retrieved_content is None:
        return []

    if retrieved_content.retrieval_status != "success":
        return []

    text = retrieved_content.text

    if not text or not text.strip():
        return []

    metadata = {
        "title": research_source.source.title,
        "source_url": str(research_source.source.url),
        "source_category": research_source.evaluation.source_category,
        "verification_status": (
            research_source.verification.verification_status
        ),
        "search_query": research_source.search_query,
    }

    verification = research_source.verification

    # Optional bibliographic metadata.
    if verification.doi:
        metadata["doi"] = verification.doi

    if verification.publication_name:
        metadata["publication_name"] = (
            verification.publication_name
        )

    if verification.publication_year:
        metadata["publication_year"] = (
            verification.publication_year
        )

    if verification.publisher:
        metadata["publisher"] = verification.publisher

    if verification.authors:
        metadata["authors"] = [
            author.model_dump(exclude_none=True)
            for author in verification.authors
        ]

    if verification.volume:
        metadata["volume"] = verification.volume

    if verification.issue:
        metadata["issue"] = verification.issue

    if verification.page:
        metadata["page"] = verification.page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    source_document = Document(
        page_content=text,
        metadata=metadata,
    )

    chunks = splitter.split_documents([source_document])

    # Give every chunk an index within its original source.
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks
