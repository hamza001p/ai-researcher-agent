
import hashlib
import json
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.embeddings import get_embeddings


COLLECTION_NAME = "research_documents"
PERSIST_DIRECTORY = "data/chroma_db"


def get_vector_store() -> Chroma:
    """
    Initialize a persistent ChromaDB vector store.
    """

    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )


def _generate_chunk_ids(chunks: list[Document]) -> list[str]:
    """
    Generate deterministic IDs for research chunks.
    """

    chunk_ids = []

    for index, chunk in enumerate(chunks):
        identity = {
            "source_url": chunk.metadata.get("source_url", ""),
            "chunk_index": chunk.metadata.get("chunk_index", index),
            "content": chunk.page_content,
        }

        identity_string = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False,
        )

        chunk_id = hashlib.sha256(
            identity_string.encode("utf-8")
        ).hexdigest()

        chunk_ids.append(chunk_id)

    return chunk_ids


def add_chunks_to_vector_store(
    chunks: list[Document],
) -> list[str]:
    """
    Generate embeddings and upsert research chunks into ChromaDB.

    Existing IDs are updated instead of creating duplicate records.
    """

    if not chunks:
        return []

    vector_store = get_vector_store()

    chunk_ids = _generate_chunk_ids(chunks)

    return vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids,
    )

def delete_source_chunks(source_url: str) -> None:
    """
    Delete all stored chunks belonging to a specific research source.
    """

    if not source_url or not source_url.strip():
        raise ValueError("A valid source URL is required.")

    vector_store = get_vector_store()

    vector_store.delete(
        where={"source_url": source_url.strip()}
    )

def replace_source_chunks(
    source_url: str,
    chunks: list[Document],
) -> list[str]:
    """
    Replace outdated chunks with updated chunks for one source.

    New chunks are stored before outdated chunks are deleted.
    """

    if not source_url or not source_url.strip():
        raise ValueError("A valid source URL is required.")

    if not chunks:
        raise ValueError("Updated chunks cannot be empty.")

    normalized_url = source_url.strip()

    for chunk in chunks:
        chunk_source_url = chunk.metadata.get("source_url")

        if chunk_source_url != normalized_url:
            raise ValueError(
                "All chunks must belong to the specified source URL."
            )

    vector_store = get_vector_store()

    existing_data = vector_store.get(
        where={"source_url": normalized_url}
    )

    existing_ids = set(existing_data["ids"])

    new_ids = _generate_chunk_ids(chunks)

    vector_store.add_documents(
        documents=chunks,
        ids=new_ids,
    )

    stale_ids = existing_ids - set(new_ids)

    if stale_ids:
        vector_store.delete(ids=list(stale_ids))

    return new_ids
