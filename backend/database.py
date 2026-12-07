"""SQLite database manager for documents, vector chunks, and rate-limit logs."""

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from backend.config import settings


def init_db() -> None:
    """Create database tables if they do not already exist and enable WAL mode."""
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                filename TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                full_text TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                filename TEXT NOT NULL,
                page_num INTEGER NOT NULL DEFAULT 1,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_mode
                ON chunks(mode);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc
                ON chunks(doc_id);

            CREATE TABLE IF NOT EXISTS rate_limit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_rate_limit_created
                ON rate_limit_logs(created_at);
            """
        )


@contextmanager
def get_conn(immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory, foreign keys, and busy timeout enabled."""
    conn = sqlite3.connect(str(settings.db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if immediate:
        conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_document(
    doc_id: str,
    mode: str,
    filename: str,
    page_count: int,
    chunk_count: int,
    full_text: str,
    created_at: float,
) -> None:
    """Insert a processed document record."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, mode, filename, page_count, chunk_count, full_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, mode, filename, page_count, chunk_count, full_text, created_at),
        )


def insert_chunks(rows: list[tuple[str, str, str, int, int, str, bytes]]) -> None:
    """Bulk-insert chunk rows: (doc_id, mode, filename, page_num, chunk_index, content, embedding_blob)."""
    if not rows:
        return
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT INTO chunks (doc_id, mode, filename, page_num, chunk_index, content, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def insert_document_with_chunks(
    doc_id: str,
    mode: str,
    filename: str,
    page_count: int,
    chunk_count: int,
    full_text: str,
    created_at: float,
    chunk_rows: list[tuple[str, str, str, int, int, str, bytes]],
) -> None:
    """Atomically insert a document record and its chunk rows in a single transaction."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, mode, filename, page_count, chunk_count, full_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, mode, filename, page_count, chunk_count, full_text, created_at),
        )
        if chunk_rows:
            conn.executemany(
                """
                INSERT INTO chunks (doc_id, mode, filename, page_num, chunk_index, content, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )


def list_documents(mode: str) -> list[dict[str, Any]]:
    """Return metadata for all documents belonging to a mode."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT id, mode, filename, page_count, chunk_count, created_at
            FROM documents
            WHERE mode = ?
            ORDER BY created_at DESC
            """,
            (mode,),
        )
        return [dict(row) for row in cur.fetchall()]


def get_mode_chunks(mode: str) -> list[dict[str, Any]]:
    """Fetch all chunks and their embedding BLOBs for a mode."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT c.id, c.doc_id, c.mode, c.filename, c.page_num, c.chunk_index, c.content, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.mode = ?
            """,
            (mode,),
        )
        return [dict(row) for row in cur.fetchall()]


def get_all_documents_with_text(mode: str) -> list[dict[str, Any]]:
    """Fetch all documents and their full extracted text for a mode (used in hybrid resume scoring)."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT id, filename, page_count, chunk_count, full_text, created_at
            FROM documents
            WHERE mode = ?
            ORDER BY created_at DESC
            """,
            (mode,),
        )
        return [dict(row) for row in cur.fetchall()]


def delete_document(doc_id: str, mode: str | None = None) -> bool:
    """Delete a document and its chunks by ID, optionally scoped to a mode."""
    with get_conn() as conn:
        if mode is not None:
            cur = conn.execute(
                "DELETE FROM documents WHERE id = ? AND mode = ?",
                (doc_id, mode),
            )
        else:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0


def clear_mode_documents(mode: str) -> int:
    """Delete all documents for a specific mode."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM documents WHERE mode = ?", (mode,))
        return cur.rowcount
 