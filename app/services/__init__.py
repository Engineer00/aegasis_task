"""
Document ingestion, vector search, and answer generation.

Stateless where possible; the vector store is the only in-memory state.
LangChain for chunking and loaders; optional LangChain RAG chain.
"""

from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.llm import generate_answer
from app.services.loaders import LoadedDocument, load_from_file, load_from_path
from app.services.vector_store import VectorStore

__all__ = [
    "chunk_text",
    "embed_texts",
    "generate_answer",
    "LoadedDocument",
    "load_from_file",
    "load_from_path",
    "VectorStore",
]
