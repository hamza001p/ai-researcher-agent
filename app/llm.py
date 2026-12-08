import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()


def get_llm() -> BaseChatModel:
    """
    Initialize an LLM according to the configured provider.
    """

    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Check your .env file."
            )

        model_name = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b"
        )

        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0.2,
        )

    elif provider == "ollama":
        model_name = os.getenv(
            "OLLAMA_MODEL",
            "qwen2.5:3b"
        )

        return ChatOllama(
            model=model_name,
            temperature=0.2,
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}"
        )