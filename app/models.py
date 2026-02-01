"""
API request and response shapes.

Pydantic models for FastAPI: validation and OpenAPI schema generation.
"""

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    title: str = Field(..., min_length=1, description="Document title")
    content: str = Field(..., description="Plain text body")


class DocumentsInput(BaseModel):
    documents: list[DocumentInput] = Field(..., min_length=1)


class QueryInput(BaseModel):
    question: str = Field(..., min_length=1, description="Question to answer from indexed docs")


class SourceChunk(BaseModel):
    doc_id: str = Field(..., description="Source document id")
    title: str = Field(..., description="Source document title")
    content: str = Field(..., description="Chunk text used as context")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Answer from the LLM")
    sources: list[SourceChunk] = Field(..., description="Chunks used as context (for citations)")


class DocumentInfo(BaseModel):
    id: str = Field(..., description="Document id")
    title: str = Field(..., description="Document title")
