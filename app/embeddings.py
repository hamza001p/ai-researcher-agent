
import os

from langchain_ollama import OllamaEmbeddings


def get_embeddings() -> OllamaEmbeddings:
    """
    Initialize the local Ollama embedding model.
    """

    model_name = os.getenv(
        "OLLAMA_EMBEDDING_MODEL",
        "nomic-embed-text",
    )

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    )

    return OllamaEmbeddings(
        model=model_name,
        base_url=base_url,
    )
