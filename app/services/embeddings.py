"""
OpenAI embeddings for chunks and queries.

Same model for indexing and querying so similarity search is in one space.
"""

from openai import AsyncOpenAI

from app.config import settings

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your environment or .env file."
            )
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches (embedding_batch_size). Returns one vector per non-empty input, in order."""
    if not texts:
        return []

    # OpenAI embedding API skips empty strings; we filter for predictability
    non_empty = [t.strip() for t in texts if t.strip()]
    if not non_empty:
        return []

    client = _get_client()
    batch_size = settings.embedding_batch_size
    all_embeddings: list[list[float]] = []

    for start in range(0, len(non_empty), batch_size):
        batch = non_empty[start : start + batch_size]
        response = await client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
        by_index = {item.index: item.embedding for item in response.data}
        all_embeddings.extend([by_index[i] for i in range(len(batch))])

    return all_embeddings
