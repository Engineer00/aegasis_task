"""
FAISS-backed vector store with per-chunk metadata.

Vectors and metadata live in parallel lists so we can rebuild the index
on delete (FAISS has no per-vector delete). Not thread-safe.
"""

from __future__ import annotations

from typing import NamedTuple

import faiss
import numpy as np

from app.config import settings


class ChunkMetadata(NamedTuple):
    doc_id: str
    title: str
    content: str


class VectorStore:
    """FAISS index plus metadata; supports add, search, list_documents, delete_by_doc_id."""

    def __init__(self) -> None:
        self._dimension: int | None = None
        self._index: faiss.IndexFlatL2 | None = None
        self._vectors: list[np.ndarray] = []
        self._metadata: list[ChunkMetadata] = []
        self._doc_registry: dict[str, str] = {}  # empty docs still listed

    def _ensure_index(self, dimension: int) -> None:
        self._dimension = dimension
        self._index = faiss.IndexFlatL2(dimension)

    def _rebuild_index(self) -> None:
        if not self._vectors:
            self._index = None
            self._dimension = None
            return
        dim = int(self._vectors[0].shape[-1])
        self._ensure_index(dim)
        matrix = np.vstack([v.astype(np.float32) if v.dtype != np.float32 else v for v in self._vectors])
        assert self._index is not None
        self._index.reset()
        self._index.add(matrix)

    def add(
        self,
        vectors: np.ndarray,
        metadata: list[ChunkMetadata],
    ) -> None:
        """Append vectors and metadata. len(metadata) must equal number of vectors."""
        if len(metadata) != len(vectors):
            raise ValueError(
                f"metadata length ({len(metadata)}) must match number of vectors ({len(vectors)})"
            )
        if len(vectors) == 0:
            return

        n, dim = vectors.shape
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)

        if self._index is None:
            self._ensure_index(dim)

        if self._dimension != dim:
            raise ValueError(
                f"Vector dimension {dim} does not match store dimension {self._dimension}"
            )

        for i in range(n):
            self._vectors.append(vectors[i : i + 1].copy())
            self._metadata.append(metadata[i])

        assert self._index is not None
        self._index.add(vectors)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int | None = None,
    ) -> list[ChunkMetadata]:
        """Nearest top_k chunks by L2 distance. Query shape (dim,) or (1, dim)."""
        k = top_k if top_k is not None else settings.query_top_k
        if self._index is None or not self._metadata:
            return []

        num_vectors = self._index.ntotal
        k = min(k, num_vectors)

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32)

        _, indices = self._index.search(query_vector, k)
        result_indices = indices[0].tolist()

        return [self._metadata[i] for i in result_indices if 0 <= i < len(self._metadata)]

    def register_document(self, doc_id: str, title: str) -> None:
        """Register a doc with no chunks so it still appears in list_documents."""
        self._doc_registry[doc_id] = title

    def list_documents(self) -> list[tuple[str, str]]:
        """All unique (doc_id, title). Chunks first, then registry; no duplicates."""
        seen: set[str] = set()
        result: list[tuple[str, str]] = []
        for meta in self._metadata:
            if meta.doc_id not in seen:
                seen.add(meta.doc_id)
                result.append((meta.doc_id, meta.title))
        for doc_id, title in self._doc_registry.items():
            if doc_id not in seen:
                seen.add(doc_id)
                result.append((doc_id, title))
        return result

    def delete_by_doc_id(self, doc_id: str) -> bool:
        """Remove all chunks for this doc and rebuild the index; remove from registry if present."""
        had_chunks = False
        indices_to_keep = [i for i, meta in enumerate(self._metadata) if meta.doc_id != doc_id]
        if len(indices_to_keep) != len(self._metadata):
            had_chunks = True
            self._vectors = [self._vectors[i] for i in indices_to_keep]
            self._metadata = [self._metadata[i] for i in indices_to_keep]
            self._rebuild_index()

        if doc_id in self._doc_registry:
            del self._doc_registry[doc_id]
            return True
        return had_chunks
