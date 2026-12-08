
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    model_validator,
)


class RetrievedContent(BaseModel):
    """Stores content extracted from an external research source."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    url: HttpUrl

    content_type: Literal[
        "html",
        "pdf",
        "unknown",
    ]

    text: str = ""

    retrieval_status: Literal[
        "success",
        "failed",
    ]

    error_message: str | None = None

    @model_validator(mode="after")
    def validate_retrieval_result(self):

        if self.retrieval_status == "failed":
            if not self.error_message:
                raise ValueError(
                    "Failed retrieval must include an error message."
                )

            if self.text:
                raise ValueError(
                    "Failed retrieval cannot contain extracted text."
                )

        if self.retrieval_status == "success":
            if not self.text:
                raise ValueError(
                    "Successful retrieval must contain extracted text."
                )

            if self.error_message:
                raise ValueError(
                    "Successful retrieval cannot contain an error message."
                )

        return self

    @classmethod
    def failed(
        cls,
        url: str,
        error_message: str,
        content_type: Literal["html", "pdf", "unknown"] = "unknown",
    ) -> "RetrievedContent":
        """Build a consistent result when retrieval fails."""

        return cls(
            url=url,
            content_type=content_type,
            text="",
            retrieval_status="failed",
            error_message=error_message,
        )
