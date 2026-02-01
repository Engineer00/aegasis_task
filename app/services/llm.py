"""
Answer generation from retrieved context via OpenAI Chat.

Builds a prompt from the question and retrieved chunks, calls the configured
chat model, and returns (or streams) the answer. Behaviour is driven by
shared prompt text in prompts.py.
"""

from openai import AsyncOpenAI

from app.config import settings
from app.services.prompts import RAG_SYSTEM_PROMPT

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


def _build_context_block(chunk_texts: list[str]) -> str:
    """Format chunks into one block; truncate if over max_context_chars."""
    if not chunk_texts:
        return "(No relevant passages found.)"
    joined = "\n\n---\n\n".join(chunk_texts)
    if len(joined) <= settings.max_context_chars:
        return joined
    return joined[: settings.max_context_chars] + "\n\n[Context truncated for length.]"


def _user_message(question: str, context: str) -> str:
    return (
        f"Context from the uploaded document(s):\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer in a helpful, accurate, and human-like way:"
    )


async def generate_answer(question: str, context_chunks: list[str]) -> str:
    """
    Answer the question using only the given context chunks.

    The model is instructed to stick to the context and to say when
    the answer isn’t there, which keeps hallucination in check when
    used with vector search.
    """
    client = _get_client()
    context = _build_context_block(context_chunks)
    response = await client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(question, context)},
        ],
        temperature=0,
        max_tokens=settings.max_answer_tokens,
    )
    choice = response.choices[0]
    return (choice.message.content or "").strip()


async def generate_answer_stream(question: str, context_chunks: list[str]):
    """Stream the answer token-by-token; same behaviour as generate_answer, lower perceived latency."""
    client = _get_client()
    context = _build_context_block(context_chunks)
    stream = await client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(question, context)},
        ],
        temperature=0,
        stream=True,
        max_tokens=settings.max_answer_tokens,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
