import os
from unittest.mock import patch

from langchain_core.documents import Document

from app.services.vector_store import add_chunks_to_vector_store
from app.services.vector_store import delete_source_chunks
from langchain_chroma import Chroma
from app.services.vector_store import replace_source_chunks
from app.embeddings import get_embeddings
from app.services.vector_store import (
    COLLECTION_NAME,
    PERSIST_DIRECTORY,
    get_vector_store,
)


def test_vector_store_initializes_successfully():
    vector_store = get_vector_store()

    assert vector_store is not None
    assert vector_store._collection.name == COLLECTION_NAME


def test_vector_store_uses_persistent_directory():
    get_vector_store()

    assert os.path.isdir(PERSIST_DIRECTORY)

def test_empty_chunks_return_empty_ids():
    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        result = add_chunks_to_vector_store([])

    assert result == []
    mock_get_store.assert_not_called()





def test_chunks_are_added_to_vector_store():
    chunks = [
        Document(
            page_content="Artificial intelligence research.",
            metadata={
                "title": "AI Research",
                "source_url": "https://example.com/research",
                "chunk_index": 0,
            },
        )
    ]

    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        mock_store = mock_get_store.return_value

        mock_store.add_documents.side_effect = (
            lambda documents, ids: ids
        )

        result = add_chunks_to_vector_store(chunks)

    assert len(result) == 1
    assert len(result[0]) == 64

    mock_store.add_documents.assert_called_once()

    call_kwargs = mock_store.add_documents.call_args.kwargs

    assert call_kwargs["documents"] == chunks
    assert call_kwargs["ids"] == result

def test_real_chunks_are_stored_and_retrieved(tmp_path, monkeypatch):
    embeddings = get_embeddings()

    test_store = Chroma(
        collection_name="test_research_documents",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "chroma_test"),
    )

    monkeypatch.setattr(
        "app.services.vector_store.get_vector_store",
        lambda: test_store,
    )

    chunks = [
        Document(
            page_content=(
                "Artificial intelligence and machine learning "
                "are transforming modern healthcare research."
            ),
            metadata={
                "title": "AI in Healthcare",
                "source_url": "https://example.com/ai-healthcare",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content=(
                "Climate change affects global temperatures "
                "and environmental sustainability."
            ),
            metadata={
                "title": "Climate Research",
                "source_url": "https://example.com/climate",
                "chunk_index": 0,
            },
        ),
    ]

    ids = add_chunks_to_vector_store(chunks)

    assert len(ids) == 2

    results = test_store.similarity_search(
        "Machine learning applications in healthcare",
        k=1,
    )

    assert len(results) == 1
    assert results[0].metadata["title"] == "AI in Healthcare"
    assert "machine learning" in results[0].page_content.lower()

def test_same_chunks_generate_same_ids():
    chunk = Document(
        page_content="Artificial intelligence research.",
        metadata={
            "source_url": "https://example.com/research",
            "chunk_index": 0,
        },
    )

    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        mock_get_store.return_value.add_documents.side_effect = (
            lambda documents, ids: ids
        )

        first_ids = add_chunks_to_vector_store([chunk])
        second_ids = add_chunks_to_vector_store([chunk])

    assert first_ids == second_ids


def test_updated_chunk_content_generates_different_id():
    original = Document(
        page_content="Original research content.",
        metadata={
            "source_url": "https://example.com/research",
            "chunk_index": 0,
        },
    )

    updated = Document(
        page_content="Updated research content.",
        metadata={
            "source_url": "https://example.com/research",
            "chunk_index": 0,
        },
    )

    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        mock_get_store.return_value.add_documents.side_effect = (
            lambda documents, ids: ids
        )

        original_ids = add_chunks_to_vector_store([original])
        updated_ids = add_chunks_to_vector_store([updated])

    assert original_ids != updated_ids

def test_delete_source_chunks_uses_source_url_filter():
    source_url = "https://example.com/research"

    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        delete_source_chunks(source_url)

    mock_get_store.return_value.delete.assert_called_once_with(
        where={"source_url": source_url}
    )


def test_delete_source_chunks_rejects_empty_url():
    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        try:
            delete_source_chunks("")
            assert False, "Expected ValueError"
        except ValueError as error:
            assert str(error) == "A valid source URL is required."

    mock_get_store.assert_not_called()

def test_deleting_source_chunks_preserves_other_sources(
    tmp_path,
    monkeypatch,
):
    embeddings = get_embeddings()

    test_store = Chroma(
        collection_name="test_source_deletion",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "chroma_delete_test"),
    )

    monkeypatch.setattr(
        "app.services.vector_store.get_vector_store",
        lambda: test_store,
    )

    chunks = [
        Document(
            page_content="AI research paper first section.",
            metadata={
                "source_url": "https://example.com/source-a",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content="AI research paper second section.",
            metadata={
                "source_url": "https://example.com/source-a",
                "chunk_index": 1,
            },
        ),
        Document(
            page_content="Climate research paper section.",
            metadata={
                "source_url": "https://example.com/source-b",
                "chunk_index": 0,
            },
        ),
    ]

    add_chunks_to_vector_store(chunks)

    delete_source_chunks("https://example.com/source-a")

    source_a = test_store.get(
        where={"source_url": "https://example.com/source-a"}
    )

    source_b = test_store.get(
        where={"source_url": "https://example.com/source-b"}
    )

    assert source_a["ids"] == []
    assert len(source_b["ids"]) == 1

def test_replacing_source_chunks_removes_old_chunks_and_preserves_others(
    tmp_path,
    monkeypatch,
):
    embeddings = get_embeddings()

    test_store = Chroma(
        collection_name="test_source_replacement",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "chroma_replace_test"),
    )

    monkeypatch.setattr(
        "app.services.vector_store.get_vector_store",
        lambda: test_store,
    )

    source_a = "https://example.com/source-a"
    source_b = "https://example.com/source-b"

    old_chunks = [
        Document(
            page_content="Old research content section one.",
            metadata={
                "source_url": source_a,
                "chunk_index": 0,
            },
        ),
        Document(
            page_content="Old research content section two.",
            metadata={
                "source_url": source_a,
                "chunk_index": 1,
            },
        ),
        Document(
            page_content="Another independent climate research paper.",
            metadata={
                "source_url": source_b,
                "chunk_index": 0,
            },
        ),
    ]

    add_chunks_to_vector_store(old_chunks)

    updated_chunks = [
        Document(
            page_content="Updated research content section one.",
            metadata={
                "source_url": source_a,
                "chunk_index": 0,
            },
        ),
    ]

    new_ids = replace_source_chunks(
        source_url=source_a,
        chunks=updated_chunks,
    )

    source_a_data = test_store.get(
        where={"source_url": source_a}
    )

    source_b_data = test_store.get(
        where={"source_url": source_b}
    )

    assert source_a_data["ids"] == new_ids
    assert len(source_a_data["ids"]) == 1
    assert len(source_b_data["ids"]) == 1

    assert (
        source_a_data["documents"][0]
        == "Updated research content section one."
    )

def test_replace_source_chunks_rejects_empty_chunks():
    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        try:
            replace_source_chunks(
                "https://example.com/research",
                [],
            )
            assert False, "Expected ValueError"
        except ValueError as error:
            assert str(error) == "Updated chunks cannot be empty."

    mock_get_store.assert_not_called()


def test_replace_source_chunks_rejects_mismatched_source():
    chunk = Document(
        page_content="Research content.",
        metadata={
            "source_url": "https://example.com/source-b",
        },
    )

    with patch(
        "app.services.vector_store.get_vector_store"
    ) as mock_get_store:

        try:
            replace_source_chunks(
                "https://example.com/source-a",
                [chunk],
            )
            assert False, "Expected ValueError"
        except ValueError as error:
            assert str(error) == (
                "All chunks must belong to the specified source URL."
            )

    mock_get_store.assert_not_called()
