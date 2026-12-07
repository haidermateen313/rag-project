"""LangChain-powered RAG engine: PDF parsing, RecursiveCharacterTextSplitter, GoogleGenerativeAIEmbeddings, and SQLiteVectorRetriever."""

import array
import io
import logging
import math
import time
import uuid
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from backend.config import settings
from backend.database import (
    get_mode_chunks,
    insert_document_with_chunks,
)

logger = logging.getLogger(__name__)

VALID_MODES = ("study", "resume", "knowledge")
EMBED_BATCH_SIZE = 50


def _require_api_key() -> str:
    """Validate and return the configured Gemini API key."""
    api_key = settings.gemini_api_key.strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Please set it in your .env file."
        )
    return api_key


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return a LangChain GoogleGenerativeAIEmbeddings instance."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=_require_api_key(),
    )


def get_llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Return a LangChain ChatGoogleGenerativeAI instance."""
    return ChatGoogleGenerativeAI(
        model=settings.chat_model,
        google_api_key=_require_api_key(),
        temperature=temperature,
    )


def extract_llm_text(response: Any) -> str:
    """Safely extract plain text from a string, AIMessage, or structured content-part list."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val)
            else:
                text_val = getattr(item, "text", None)
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val)
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


def extract_pdf_documents(filename: str, file_bytes: bytes) -> list[Document]:
    """Extract PDF pages into LangChain Document objects with page metadata."""
    if not file_bytes:
        raise ValueError(f"'{filename}' is empty.")
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise ValueError(f"'{filename}' is not a valid PDF file.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except FileNotDecryptedError:
        raise ValueError(
            f"'{filename}' is password-protected or encrypted and cannot be processed."
        ) from None
    except Exception:
        logger.warning("Failed to open PDF '%s'", filename)
        raise ValueError(
            f"Unable to read '{filename}'. The PDF file appears corrupted or invalid."
        ) from None

    if getattr(reader, "is_encrypted", False):
        raise ValueError(
            f"'{filename}' is password-protected or encrypted and cannot be processed."
        )

    docs: list[Document] = []
    try:
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = " ".join(raw.split())
            if cleaned:
                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={"filename": filename, "page_num": idx},
                    )
                )
    except FileNotDecryptedError:
        raise ValueError(
            f"'{filename}' is password-protected or encrypted and cannot be processed."
        ) from None
    except Exception:
        logger.warning("Failed to extract text from PDF '%s'", filename)
        raise ValueError(
            f"Unable to extract text from '{filename}'. The PDF file appears corrupted or invalid."
        ) from None

    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split LangChain Documents using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(docs)


def _normalize_vector(vec: list[float]) -> array.array:
    """L2-normalize a float vector and pack as float32 array."""
    if not vec:
        raise ValueError("Embedding vector must not be empty.")
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return array.array("f", (v / norm for v in vec))


def _blob_to_array(blob: bytes) -> array.array:
    """Validate and unpack a float32 embedding BLOB."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) == 0 or len(blob) % 4 != 0:
        raise ValueError("Corrupt embedding BLOB: invalid byte length.")
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _cosine_sim(a: array.array, b: array.array) -> float:
    """Dot product of two L2-normalized float32 arrays of matching dimension."""
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Embedding vectors must not be empty.")
    if len(a) != len(b):
        raise ValueError(f"Embedding dimension mismatch: {len(a)} != {len(b)}.")
    return math.fsum(x * y for x, y in zip(a, b))


def ingest_pdf(mode: str, filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Parse a PDF into LangChain Documents, split, batch-embed, and persist to SQLite."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode: {mode}")

    page_docs = extract_pdf_documents(filename, file_bytes)
    if not page_docs:
        raise ValueError(f"No readable text found in '{filename}'.")

    chunk_docs = split_documents(page_docs)
    if not chunk_docs:
        raise ValueError(f"No readable text chunks found in '{filename}'.")
    texts = [doc.page_content for doc in chunk_docs]

    embeddings_client = get_embeddings()
    vectors: list[array.array] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        batch_vecs = embeddings_client.embed_documents(batch)
        for vec in batch_vecs:
            if not vec:
                raise ValueError(f"Embedding generation returned an empty vector for '{filename}'.")
            vectors.append(_normalize_vector(vec))

    if len(vectors) != len(chunk_docs):
        raise ValueError(
            f"Embedding count mismatch for '{filename}': expected {len(chunk_docs)}, got {len(vectors)}."
        )

    doc_id = uuid.uuid4().hex[:12]
    full_text = "\n\n".join(
        f"[Page {d.metadata['page_num']}] {d.page_content}" for d in page_docs
    )
    chunk_rows = [
        (
            doc_id,
            mode,
            filename,
            int(doc.metadata.get("page_num", 1)),
            chunk_idx,
            doc.page_content,
            vec.tobytes(),
        )
        for chunk_idx, (doc, vec) in enumerate(zip(chunk_docs, vectors))
    ]
    insert_document_with_chunks(
        doc_id=doc_id,
        mode=mode,
        filename=filename,
        page_count=len(page_docs),
        chunk_count=len(chunk_docs),
        full_text=full_text,
        created_at=time.time(),
        chunk_rows=chunk_rows,
    )

    return {
        "id": doc_id,
        "mode": mode,
        "filename": filename,
        "page_count": len(page_docs),
        "chunk_count": len(chunk_docs),
    }


class SQLiteVectorRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by SQLite-persisted normalized embeddings."""

    mode: str = Field(...)
    top_k: int = Field(default=8)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        _ = run_manager
        rows = get_mode_chunks(self.mode)
        if not rows:
            return []

        q_vec = _normalize_vector(get_embeddings().embed_query(query))
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            blob = row.pop("embedding")
            try:
                vec = _blob_to_array(blob)
                score = round(_cosine_sim(q_vec, vec), 4)
            except ValueError as exc:
                logger.warning(
                    "Skipping chunk %s (doc %s) due to invalid embedding: %s",
                    row.get("id"),
                    row.get("doc_id"),
                    exc,
                )
                continue
            scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Document(
                page_content=row["content"],
                metadata={
                    "doc_id": row["doc_id"],
                    "filename": row["filename"],
                    "page_num": row["page_num"],
                    "chunk_index": row["chunk_index"],
                    "score": score,
                },
            )
            for score, row in scored[: self.top_k]
        ]


def reset_mode_index(mode: str) -> None:
    """No-op kept for API compatibility (vectors are stored in SQLite)."""
    _ = mode
