"""Shared test helpers and isolation utilities for the AetherRAG automated test suite."""

import io
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pypdf import PdfReader, PdfWriter

from backend.config import settings
from backend.database import init_db


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid multi-page PDF byte payload containing the given page strings."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = add_obj(b"")
    page_ids: list[int] = []

    for text in pages:
        if text:
            escaped = (
                text.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1", errors="replace")
        else:
            stream = b""
        content_id = add_obj(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode() + obj + b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return buf.getvalue()


def make_blank_pdf_bytes(page_count: int = 1) -> bytes:
    """Create a valid PDF with blank pages containing no extractable text."""
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_encrypted_pdf_bytes(password: str = "secret") -> bytes:
    """Create a password-encrypted PDF payload."""
    base_bytes = make_pdf_bytes(["Confidential page content"])
    reader = PdfReader(io.BytesIO(base_bytes))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class DeterministicEmbeddings:
    """Deterministic local fake embeddings matching GoogleGenerativeAIEmbeddings interface."""

    def __init__(self, dim: int = 8, fixed_vector: list[float] | None = None) -> None:
        self.dim = dim
        self.fixed_vector = fixed_vector
        self.calls: list[tuple[str, Any]] = []

    def _encode(self, text: str) -> list[float]:
        if self.fixed_vector is not None:
            return list(self.fixed_vector)
        vec = [0.0] * self.dim
        lower = text.lower()
        for idx, ch in enumerate(lower):
            vec[(ord(ch) + idx) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("embed_documents", list(texts)))
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("embed_query", text))
        return self._encode(text)


def make_fake_llm(response_content: str | list[dict[str, Any]]):
    """Build an LCEL-compatible Runnable returning an AIMessage with string or block content."""
    return RunnableLambda(lambda _prompt_val: AIMessage(content=response_content))


class IsolatedVaultTestCase(unittest.TestCase):
    """Base TestCase isolating settings.db_path and upload_dir in a temporary directory."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp_dir.name)
        self._orig_db_path = settings.db_path
        self._orig_upload_dir = settings.upload_dir
        self._orig_max_req = settings.rate_limit_max_requests
        self._orig_window = settings.rate_limit_window_seconds
        self._orig_api_key = settings.gemini_api_key

        settings.db_path = self.tmp_path / "test_rag_vault.db"
        settings.upload_dir = self.tmp_path / "uploads"
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        init_db()

    def tearDown(self) -> None:
        settings.db_path = self._orig_db_path
        settings.upload_dir = self._orig_upload_dir
        settings.rate_limit_max_requests = self._orig_max_req
        settings.rate_limit_window_seconds = self._orig_window
        settings.gemini_api_key = self._orig_api_key
        self._tmp_dir.cleanup()
        super().tearDown()
