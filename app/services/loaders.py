"""
Load documents from disk or uploads (TXT, PDF, Markdown).

LangChain loaders when available; file size capped by max_file_size_mb.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from app.config import settings

try:
    from langchain_community.document_loaders import PyPDFLoader
    _HAS_LANGCHAIN_LOADERS = True
except ImportError:
    _HAS_LANGCHAIN_LOADERS = False


class LoadedDocument:
    """Title (e.g. filename) and plain text content."""

    def __init__(self, title: str, content: str) -> None:
        self.title = title
        self.content = content.strip()


def _title_from_filename(filename: str) -> str:
    return Path(filename).stem or filename


def _max_bytes() -> int:
    return int(settings.max_file_size_mb * 1024 * 1024)


def load_from_path(file_path: str | Path) -> LoadedDocument:
    """Load one document from path. .txt/.md as UTF-8; .pdf via LangChain. Rejects oversize files."""
    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes > _max_bytes():
        raise ValueError(
            f"File too large: {path.name} is {size_bytes / (1024*1024):.1f} MB; "
            f"maximum allowed is {settings.max_file_size_mb} MB."
        )
    suffix = path.suffix.lower()
    title = _title_from_filename(path.name)

    if suffix == ".txt":
        content = path.read_text(encoding="utf-8", errors="replace")
        return LoadedDocument(title=title, content=content)
    if suffix == ".md":
        content = path.read_text(encoding="utf-8", errors="replace")
        return LoadedDocument(title=title, content=content)
    if suffix == ".pdf":
        if not _HAS_LANGCHAIN_LOADERS:
            raise ValueError("PDF support requires langchain-community (and pypdf). Install with: pip install langchain-community pypdf")
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        content = "\n\n".join(d.page_content for d in docs if d.page_content.strip())
        return LoadedDocument(title=title, content=content)
    raise ValueError(f"Unsupported file type: {suffix}. Use .txt, .pdf, or .md.")


def load_from_file(
    filename: str,
    file_obj: BinaryIO,
    *,
    content_type: str | None = None,
) -> LoadedDocument:
    """Load from an in-memory file (e.g. upload). Type from extension or content_type; PDF via temp file."""
    raw = file_obj.read()
    if len(raw) > _max_bytes():
        raise ValueError(
            f"File too large: {filename} is {len(raw) / (1024*1024):.1f} MB; "
            f"maximum allowed is {settings.max_file_size_mb} MB."
        )
    title = _title_from_filename(filename)
    suffix = Path(filename).suffix.lower()
    if content_type and "pdf" in content_type:
        suffix = ".pdf"
    elif content_type and "markdown" in content_type:
        suffix = ".md"

    if suffix in (".txt", ".md"):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        return LoadedDocument(title=title, content=text)

    if suffix == ".pdf":
        if not _HAS_LANGCHAIN_LOADERS:
            raise ValueError("PDF support requires langchain-community and pypdf.")
        import tempfile
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(raw)
                tmp.flush()
                tmp_path = tmp.name
            return load_from_path(tmp_path)
        finally:
            if tmp_path and Path(tmp_path).exists():
                try:
                    Path(tmp_path).unlink()
                except OSError:
                    pass

    raise ValueError(f"Unsupported file type for {filename}. Use .txt, .pdf, or .md.")
