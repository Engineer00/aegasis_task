# Document Q&A API

A document-based question answering API built with Python and FastAPI. The system ingests plain-text or file-based documents (TXT, PDF, Markdown), indexes them using vector embeddings (OpenAI), and answers natural language questions by combining semantic search with an LLM. **LangChain** is used for chunking (RecursiveCharacterTextSplitter) and document loaders (TXT, PDF, MD). **FAISS** is used directly for the vector index; answers are generated via direct embed → FAISS search → OpenAI LLM.

## Features

- **Document indexing**: POST documents (title + content) or **upload files** (TXT, PDF, MD); they are chunked (LangChain splitter), embedded, and stored in a FAISS vector index with metadata (doc ID, title).
- **Semantic search**: Queries are embedded and matched against stored chunks via FAISS nearest-neighbor search.
- **Answer generation**: Queries are embedded, top-k chunks are retrieved from FAISS, and an OpenAI chat model (e.g. gpt-4o-mini) answers from that context (direct flow).
- **Document listing**: GET all indexed documents (ID and title).
- **Document deletion**: DELETE a document by ID; all its chunks are removed from the index.

## Tech Stack

| Component      | Choice                | Reason |
|----------------|-----------------------|--------|
| Language       | Python 3.12.10         | Required; see Setup. |
| Framework      | FastAPI                | Async support, automatic OpenAPI docs, validation. |
| Embeddings     | OpenAI text-embedding-ada-002 | Good quality and API stability. |
| Vector store   | FAISS (CPU)            | Local, no extra service; supports similarity search. Optional: LangChain FAISS integration available. |
| LLM            | OpenAI Chat (e.g. gpt-4o-mini) | Answer from retrieved context (direct embed → FAISS → LLM). |
| Chunking       | LangChain RecursiveCharacterTextSplitter | Splits by paragraphs/lines/sentences with overlap. |
| Loaders        | LangChain (TXT, PDF, MD) | File upload: extract text for indexing. |

## Setup

1. **Use Python 3.12.10**

   The project requires **Python 3.12.10**. If you use [pyenv](https://github.com/pyenv/pyenv), run `pyenv install 3.12.10` (if needed) and `pyenv local 3.12.10`; the `.python-version` file in the repo will also select 3.12.10 when you `cd` into the project. Otherwise, install Python 3.12.10 from [python.org](https://www.python.org/downloads/) and ensure `python --version` (or `py -3.12 --version`) shows 3.12.x.

2. **Clone the repository** (or download the code).

3. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate   # Linux / macOS
   ```

4. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

5. **Configure environment**:

   - Copy `.env.example` to `.env`.
   - Set `OPENAI_API_KEY` to your OpenAI API key. Other options (embedding model, chat model, chunk size, etc.) can be overridden in `.env` if needed.

6. **Run the API**:

   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

   Or on Windows: `run.bat` (runs without reload to avoid multiprocessing errors).

   The API will be available at `http://127.0.0.1:8000`. Interactive docs: `http://127.0.0.1:8000/docs`.

   **Note:** On Windows, avoid `--reload`; it can trigger `PermissionError: [WinError 5] Access is denied` from uvicorn’s reloader (multiprocessing). Use the command above or `run.bat`. For auto-reload during development, use WSL or Linux.

## Testing the Endpoints

Auth is enabled: set `AUTH_API_KEY` in `.env` and send it with each request (e.g. `-H "X-API-Key: YOUR_KEY"` in curl, or use the UI at `http://127.0.0.1:8000/ui` and enter the key there).

### 1. Index documents (POST /documents)

```bash
curl -X POST "http://127.0.0.1:8000/documents" ^
  -H "Content-Type: application/json" ^
  -d "{\"documents\": [{\"title\": \"Company Overview\", \"content\": \"Aegasis Labs builds document Q&A systems. We use Python, FastAPI, and FAISS.\"}, {\"title\": \"API Guide\", \"content\": \"POST /documents to index, GET /documents to list, POST /query to ask questions.\"}]}"
```

Or use the sample files under `sample_docs/`: read their contents and send them in the `documents` array (each with `title` and `content`).

Expected: `201 Created` with a JSON array of `{ "id": "<uuid>", "title": "..." }` for each document.

### 2. List documents (GET /documents)

```bash
curl "http://127.0.0.1:8000/documents"
```

Expected: `200 OK` with a list of `{ "id": "<uuid>", "title": "..." }`.

### 3. Ask a question (POST /query)

```bash
curl -X POST "http://127.0.0.1:8000/query" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"What technology does Aegasis Labs use?\"}"
```

Expected: `200 OK` with `answer` (generated text) and `sources` (chunks used).

### 4. Upload documents (POST /documents/upload)

Upload TXT, PDF, or Markdown files (LangChain loaders). Each file becomes one document; title is derived from the filename.

```bash
curl -X POST "http://127.0.0.1:8000/documents/upload" ^
  -F "files=@sample_docs/company_overview.txt" ^
  -F "files=@sample_docs/api_usage.txt"
```

Expected: `201 Created` with a JSON array of `{ "id": "<uuid>", "title": "..." }` for each file.

### 5. Delete a document (DELETE /documents/{doc_id})

Use an `id` from the POST /documents or GET /documents response:

```bash
curl -X DELETE "http://127.0.0.1:8000/documents/<doc_id>"
```

Expected: `204 No Content` if the document existed; `404 Not Found` if not.

## Project Layout

```
app/
  main.py           # FastAPI app, lifespan, routes (incl. /documents/upload)
  config.py         # Settings from env (chunk size, models, auth, etc.)
  models.py         # Pydantic request/response models
  services/
    chunking.py     # LangChain RecursiveCharacterTextSplitter (fallback: simple split)
    embeddings.py   # OpenAI embeddings
    vector_store.py # FAISS index + metadata + registry
    llm.py          # OpenAI chat answer generation
    loaders.py      # LangChain loaders (TXT, PDF, MD) for file upload
sample_docs/        # Example documents for testing
requirements.txt
README.md
```

## Configuration

Environment variables (and `.env`):

| Variable              | Default                     | Description |
|-----------------------|-----------------------------|-------------|
| OPENAI_API_KEY        | (required)                  | OpenAI API key. |
| EMBEDDING_MODEL       | text-embedding-ada-002      | Embedding model name. |
| CHAT_MODEL            | gpt-3.5-turbo               | Chat model for answers. |
| CHUNK_SIZE            | 500                         | Max characters per chunk. |
| CHUNK_OVERLAP         | 100                         | Overlap between chunks. |
| QUERY_TOP_K           | 5                           | Number of chunks retrieved for each query. |
| EMBEDDING_BATCH_SIZE  | 100                         | Chunks per embedding API call; batching avoids rate limits for huge PDFs. |
| MAX_FILE_SIZE_MB      | 100.0                       | Reject uploads larger than this (MB). |
| MAX_CONTEXT_CHARS     | 100000                      | Truncate context sent to the LLM so it fits model limits. |

## Best practices for huge PDFs / large data

- **Batched embeddings**: Chunks are embedded in batches of `EMBEDDING_BATCH_SIZE` (default 100) so large documents don’t hit rate limits or oversized requests.
- **File size limit**: Uploads larger than `MAX_FILE_SIZE_MB` are rejected with a clear error (default 100 MB).
- **Context truncation**: Retrieved context sent to the LLM is truncated to `MAX_CONTEXT_CHARS` (default 100k chars) so answers stay within model limits.
- **Chunking**: For long books or dense PDFs, use larger `CHUNK_SIZE` and `CHUNK_OVERLAP` (e.g. 1000 / 200) and higher `QUERY_TOP_K` (e.g. 40) so more relevant sections are retrieved.

## Sample Data (test data for evaluation)

The `sample_docs/` folder contains sample documents you can use to test the API:

- **company_overview.txt** – Short company/product description (Aegasis Labs, tech stack).
- **api_usage.txt** – How to use the API (index, list, delete, query).

Use them by uploading via POST /documents/upload (e.g. `curl ... -F "files=@sample_docs/company_overview.txt"`) or by pasting their contents into the `documents` array when calling POST /documents. This makes it easy to evaluate the API without preparing your own files.

## Libraries Used (and why)

- **fastapi** – Web framework and OpenAPI (async routes, automatic docs, validation).
- **uvicorn** – ASGI server to run the app.
- **openai** – Embeddings and chat completions (same embedding model for index and query).
- **faiss-cpu** – In-memory vector index for fast similarity search without an external DB.
- **numpy** – Array handling for FAISS and embeddings.
- **pydantic** / **pydantic-settings** – Config and request/response validation (env loading, types).
- **python-dotenv** – Load `.env` (used by pydantic-settings).
- **langchain** / **langchain-community** / **langchain-text-splitters** – Chunking (RecursiveCharacterTextSplitter) and document loaders (TXT, PDF, MD) so we don’t reimplement parsers.
- **pypdf** – PDF text extraction (used by LangChain PyPDFLoader for uploads).

