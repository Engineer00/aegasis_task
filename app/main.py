"""
Document Q&A API: ingest docs, index with vectors, answer questions from context.

REST API for upload/list/delete and for semantic Q&A. Vector store lives in
app state for the process lifetime; all protected routes require an API key.
"""

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

from app.config import settings
from app.models import (
    DocumentInfo,
    DocumentsInput,
    QueryInput,
    QueryResponse,
    SourceChunk,
)
from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.loaders import load_from_file
from app.services.llm import generate_answer, generate_answer_stream
from app.services.vector_store import ChunkMetadata, VectorStore

NO_DOCS_MESSAGE = "No documents indexed. Add documents via POST /documents or upload files first."


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.vector_store = VectorStore()
    yield
    app.state.vector_store = None


app = FastAPI(
    title="Document Q&A API",
    description="Upload documents, index with embeddings, ask questions. Answers are grounded in your docs.",
    lifespan=lifespan,
)


def get_vector_store(request: Request) -> VectorStore:
    store = getattr(request.app.state, "vector_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    return store


VectorStoreDep = Depends(get_vector_store)


async def verify_auth(
    x_api_key: str | None = Header(None, alias="X-API-Key"),
    authorization: str | None = Header(None),
) -> None:
    if not settings.auth_api_key:
        raise HTTPException(
            status_code=503,
            detail="Auth is enabled but AUTH_API_KEY is not set. Set AUTH_API_KEY in .env.",
        )
    key = x_api_key
    if not key and authorization and authorization.startswith("Bearer "):
        key = authorization[7:].strip()
    if not key or key != settings.auth_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


AuthDep = Depends(verify_auth)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.post("/documents", status_code=201)
async def index_documents(
    body: DocumentsInput,
    store: VectorStore = VectorStoreDep,
    _auth: None = AuthDep,
) -> list[DocumentInfo]:
    """Ingest documents: chunk, embed, and add to the index. Each gets a new UUID."""
    result: list[DocumentInfo] = []

    for doc_input in body.documents:
        doc_id = str(uuid.uuid4())
        chunks = chunk_text(doc_input.content)

        if not chunks:
            store.register_document(doc_id, doc_input.title)
            result.append(DocumentInfo(id=doc_id, title=doc_input.title))
            continue

        embeddings = await embed_texts(chunks)
        if len(embeddings) != len(chunks):
            raise HTTPException(
                status_code=502,
                detail="Embedding count did not match chunk count",
            )

        vectors = np.array(embeddings, dtype=np.float32)
        meta = [
            ChunkMetadata(doc_id=doc_id, title=doc_input.title, content=c)
            for c in chunks
        ]
        store.add(vectors, meta)
        result.append(DocumentInfo(id=doc_id, title=doc_input.title))

    return result


@app.get("/documents")
async def list_documents(
    store: VectorStore = VectorStoreDep,
    _auth: None = AuthDep,
) -> list[DocumentInfo]:
    """List every indexed document (id and title). Empty docs are included."""
    docs = store.list_documents()
    return [DocumentInfo(id=doc_id, title=title) for doc_id, title in docs]


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(
    doc_id: str,
    store: VectorStore = VectorStoreDep,
    _auth: None = AuthDep,
) -> None:
    """Remove a document and all its chunks. 404 if the id is unknown."""
    removed = store.delete_by_doc_id(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")


async def _add_document_to_store(
    store: VectorStore,
    doc_id: str,
    title: str,
    content: str,
) -> None:
    """Chunk and embed one document, then add to the store; register only if empty."""
    chunks = chunk_text(content)
    if not chunks:
        store.register_document(doc_id, title)
        return
    embeddings = await embed_texts(chunks)
    if len(embeddings) != len(chunks):
        raise HTTPException(
            status_code=502,
            detail="Embedding count did not match chunk count",
        )
    vectors = np.array(embeddings, dtype=np.float32)
    meta = [
        ChunkMetadata(doc_id=doc_id, title=title, content=c)
        for c in chunks
    ]
    store.add(vectors, meta)


@app.post("/documents/upload", status_code=201)
async def upload_documents(
    store: VectorStore = VectorStoreDep,
    files: list[UploadFile] = File(..., description="TXT, PDF, or Markdown files"),
    _auth: None = AuthDep,
) -> list[DocumentInfo]:
    """Ingest uploaded files: one document per file, title from filename. Same indexing as POST /documents."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")

    result: list[DocumentInfo] = []
    for f in files:
        doc_id = str(uuid.uuid4())
        try:
            loaded = load_from_file(
                f.filename or "document",
                f.file,
                content_type=f.content_type,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        await _add_document_to_store(store, doc_id, loaded.title, loaded.content)
        result.append(DocumentInfo(id=doc_id, title=loaded.title))
    return result


@app.post("/query")
async def query(
    body: QueryInput,
    store: VectorStore = VectorStoreDep,
    _auth: None = AuthDep,
) -> QueryResponse:
    """Answer using semantic search over indexed docs (embed → FAISS → LLM)."""
    if not store.list_documents():
        raise HTTPException(status_code=400, detail=NO_DOCS_MESSAGE)

    question_embeddings = await embed_texts([body.question])
    if not question_embeddings:
        raise HTTPException(
            status_code=400,
            detail="Question could not be embedded (e.g. empty after stripping).",
        )

    query_vector = np.array(question_embeddings[0], dtype=np.float32)
    top_chunks = store.search(query_vector, top_k=settings.query_top_k)

    if not top_chunks:
        return QueryResponse(
            answer="No relevant passages were found in the indexed documents.",
            sources=[],
        )

    context_texts = [c.content for c in top_chunks]
    answer = await generate_answer(body.question, context_texts)

    sources = [
        SourceChunk(doc_id=c.doc_id, title=c.title, content=c.content)
        for c in top_chunks
    ]

    return QueryResponse(answer=answer, sources=sources)


@app.post("/query/stream")
async def query_stream(
    body: QueryInput,
    store: VectorStore = VectorStoreDep,
    _auth: None = AuthDep,
):
    """Stream the answer token-by-token (SSE). Sources sent in the final event."""
    if not store.list_documents():
        raise HTTPException(status_code=400, detail=NO_DOCS_MESSAGE)
    question_embeddings = await embed_texts([body.question])
    if not question_embeddings:
        raise HTTPException(
            status_code=400,
            detail="Question could not be embedded (e.g. empty after stripping).",
        )
    query_vector = np.array(question_embeddings[0], dtype=np.float32)
    top_chunks = store.search(query_vector, top_k=settings.query_top_k)
    if not top_chunks:
        async def empty_stream():
            yield f"data: {json.dumps({'type': 'done', 'answer': 'No relevant passages found.', 'sources': []})}\n\n"
        return StreamingResponse(
            empty_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    context_texts = [c.content for c in top_chunks]
    sources = [
        {"doc_id": c.doc_id, "title": c.title, "content": c.content}
        for c in top_chunks
    ]

    async def event_stream():
        full = []
        async for delta in generate_answer_stream(body.question, context_texts):
            full.append(delta)
            yield f"data: {json.dumps({'type': 'chunk', 'content': delta})}\n\n"
        answer = "".join(full)
        yield f"data: {json.dumps({'type': 'done', 'answer': answer, 'sources': sources})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", response_class=RedirectResponse, status_code=302)
async def root_redirect():
    return RedirectResponse(url="/ui")


@app.get("/ui", response_class=HTMLResponse)
async def frontend():
    """Serve the UI (upload docs, ask questions)."""
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found (missing app/static/index.html)")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
