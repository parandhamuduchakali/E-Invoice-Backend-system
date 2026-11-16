"""Document question answering contract. Scores are rankings, never accuracy claims."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["auto", "text", "table", "visual"] = "auto"
    use_model: bool = False
    page_number: int | None = Field(default=None, ge=1)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


class Citation(BaseModel):
    id: str
    page_number: int
    region: list[float] | None = None
    text: str
    source: Literal["text", "table", "visual"]
    score: float


class AnswerResponse(BaseModel):
    answer: str
    mode: str
    method: str
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    abstained: bool = False


class RetrievalStatus(BaseModel):
    indexed: bool
    pages: int
    text_embedding: str
    visual_embedding: str | None
    model_available: bool
    warnings: list[str] = Field(default_factory=list)
