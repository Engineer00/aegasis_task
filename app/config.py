"""
Configuration from environment and .env.

Override any setting via env vars. Keep secrets in .env and out of version control.
"""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Document Q&A API settings. All have sensible defaults except OPENAI_API_KEY and AUTH_API_KEY."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    embedding_model: str = "text-embedding-ada-002"
    chat_model: str = "gpt-4o-mini"  # Fast and cheap; use gpt-4o for max accuracy
    chunk_size: int = 1000
    chunk_overlap: int = 200
    query_top_k: int = 40
    max_answer_tokens: int = 4096
    embedding_batch_size: int = 100
    max_file_size_mb: float = 100.0
    max_context_chars: int = 100_000
    auth_api_key: str = ""  # Required: send via X-API-Key or Authorization: Bearer

    @field_validator("chunk_size")
    @classmethod
    def chunk_size_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("chunk_size must be at least 1")
        return v

    @field_validator("chunk_overlap")
    @classmethod
    def chunk_overlap_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("chunk_overlap must be non-negative")
        return v

    @field_validator("query_top_k")
    @classmethod
    def query_top_k_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("query_top_k must be at least 1")
        return v

    @field_validator("max_answer_tokens")
    @classmethod
    def max_answer_tokens_range(cls, v: int) -> int:
        if v < 1 or v > 4096:
            raise ValueError("max_answer_tokens must be between 1 and 4096")
        return v

    @field_validator("embedding_batch_size")
    @classmethod
    def embedding_batch_size_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("embedding_batch_size must be at least 1")
        return v

    @field_validator("max_file_size_mb")
    @classmethod
    def max_file_size_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("max_file_size_mb must be positive")
        return v

    @field_validator("max_context_chars")
    @classmethod
    def max_context_chars_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_context_chars must be at least 1")
        return v


settings = Settings()
