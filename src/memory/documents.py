"""
The user's own documents: PDF, Markdown and text files, stored in the `docs`
namespace beside the web pages, never among them.

    stored = await add_document(store, embedder, "report.pdf", data)

A document is known by its file name: adding a file with the same name
replaces it. Its address is upload://<name>, and a PDF's passages carry their
page, upload://report.pdf#page=3, so a report cites the page and not only the
file. PDFs are chunked page by page for that.

A file that can't be read (a scan without a text layer, a password, text that
isn't UTF-8) is refused with the reason, never stored half-read.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import quote, unquote

from src.config import settings
from src.memory.chunker import Chunk, chunk_text
from src.memory.store import MemoryStore
from src.models.embeddings import EmbeddingClient

log = logging.getLogger(__name__)

SCHEME = "upload://"
TEXT_SUFFIXES = (".md", ".markdown", ".txt")
SUFFIXES = (".pdf", *TEXT_SUFFIXES)
MAX_NAME_CHARS = 200
# Chunks embedded per GPU turn, so a running question isn't held up by a book.
EMBED_AT_ONCE = 64


class DocumentError(ValueError):
    """The file can't be used; the message says why, for the person who sent it."""


@dataclass(frozen=True)
class Page:
    number: int | None  # 1, 2, ... in a PDF; None for text files
    text: str


@dataclass(frozen=True)
class Stored:
    name: str
    url: str
    status: str  # inserted | replaced | unchanged
    chunks: int
    pages: int | None  # None for text files
    pages_without_text: int = 0


def check_name(name: str) -> str:
    """The file name, if it's one we take; DocumentError if not."""
    name = name.strip()
    if not name or len(name) > MAX_NAME_CHARS:
        raise DocumentError(f"the file name must have 1 to {MAX_NAME_CHARS} characters")
    if "/" in name or "\\" in name or not name.isprintable():
        raise DocumentError("the file name can't contain slashes or control characters")
    if not name.lower().endswith(SUFFIXES):
        raise DocumentError(f"unsupported file type; send one of {', '.join(SUFFIXES)}")
    return name


def document_url(name: str, page: int | None = None) -> str:
    return SCHEME + quote(name) + (f"#page={page}" if page else "")


def source_label(url: str) -> str:
    """A source as a person reads it: "report.pdf, page 3" for an uploaded
    document's passage, the URL itself for a web page."""
    if not url.startswith(SCHEME):
        return url
    name, _, page = url.removeprefix(SCHEME).partition("#page=")
    return unquote(name) + (f", page {page}" if page else "")


def _pdf_pages(data: bytes) -> Iterator[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("the PDF is password-protected")
        for number, page in enumerate(reader.pages, 1):
            yield Page(number, page.extract_text() or "")
    except DocumentError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        # A malformed PDF can fail anywhere in the parser.
        log.warning("unreadable PDF: %r", exc)
        raise DocumentError("the PDF can't be read; it may be damaged") from exc


def read_pages(name: str, data: bytes) -> list[Page]:
    """The document's text, by page. Blank pages are kept, with empty text."""
    if name.lower().endswith(".pdf"):
        found = _pdf_pages(data)
    else:
        try:
            found = iter([Page(None, data.decode("utf-8-sig"))])
        except UnicodeDecodeError:
            raise DocumentError("the file isn't UTF-8 text") from None
    pages, chars = [], 0
    for page in found:
        text = page.text.replace("\x00", "").strip()  # Postgres TEXT can't hold NUL
        chars += len(text)
        if chars > settings.max_document_chars:
            raise DocumentError(
                f"the document has over {settings.max_document_chars:,} characters of text; "
                "split it into smaller files"
            )
        pages.append(Page(page.number, text))
    if not chars:
        raise DocumentError(
            "no text found in the PDF; it may be a scan, and scans aren't supported (no OCR)"
            if name.lower().endswith(".pdf")
            else "the file is empty"
        )
    return pages


def _chunks(name: str, pages: list[Page], embedder: EmbeddingClient) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        url = document_url(name, page.number)
        out += chunk_text(
            page.text,
            count_tokens=embedder.count_tokens,
            metadata={"url": url, "title": source_label(url)},
        )
    return out


async def add_document(
    store: MemoryStore, embedder: EmbeddingClient, name: str, data: bytes
) -> Stored:
    """Read, chunk, embed and store one file, replacing one of the same name."""
    name = check_name(name)
    pages = await asyncio.to_thread(read_pages, name, data)
    chunks = await asyncio.to_thread(_chunks, name, pages, embedder)
    vectors: list[list[float]] = []
    for i in range(0, len(chunks), EMBED_AT_ONCE):
        vectors += await embedder.embed_async([c.content for c in chunks[i : i + EMBED_AT_ONCE]])
    url = document_url(name)
    text = "\f".join(p.text for p in pages)
    status = await store.upsert_document(url, name, text, chunks, vectors, namespace="docs")
    paged = pages[0].number is not None
    return Stored(
        name,
        url,
        status,
        len(chunks),
        len(pages) if paged else None,
        sum(not p.text for p in pages) if paged else 0,
    )
