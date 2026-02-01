"""
Chunk documents for embedding and retrieval.

Uses LangChain RecursiveCharacterTextSplitter when available (splits on
paragraphs, lines, sentences). Otherwise a fixed-size sliding window.
"""

from app.config import settings

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    _USE_LANGCHAIN = True
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        _USE_LANGCHAIN = True
    except ImportError:
        _USE_LANGCHAIN = False


def chunk_text(
    text: str,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping chunks. Empty or whitespace-only input returns []."""
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    stripped = text.strip()
    if not stripped:
        return []

    if _USE_LANGCHAIN:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(stripped)
        return [c for c in chunks if c.strip()]
    return _chunk_text_fallback(stripped, size, overlap)


def _chunk_text_fallback(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Fixed-size sliding window when LangChain isn’t available."""
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size - 1)
    if len(text) <= chunk_size:
        return [text]
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks
