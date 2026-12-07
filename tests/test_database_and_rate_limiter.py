"""Tests for SQLite database schema, CRUD isolation, and atomic sliding-window rate limiter."""

import array
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from fastapi import HTTPException

from backend.config import settings
from backend.database import (
    clear_mode_documents,
    delete_document,
    get_all_documents_with_text,
    get_conn,
    get_mode_chunks,
    init_db,
    insert_chunks,
    insert_document,
    list_documents,
)
from backend.main import _enforce_rate_limit
from backend.rate_limiter import consume_quota, get_quota_status
from tests import IsolatedVaultTestCase


def _dummy_blob(values: list[float] | None = None) -> bytes:
    arr = array.array("f", values or [1.0, 0.0, 0.0, 0.0])
    return arr.tobytes()


class TestDatabaseManager(IsolatedVaultTestCase):
    """Tests for backend.database schema, WAL mode, compatibility, and mode-scoped operations."""

    def test_schema_init_creates_tables_indexes_and_wal_mode(self) -> None:
        with get_conn() as conn:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            indexes = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

        self.assertTrue({"documents", "chunks", "rate_limit_logs"}.issubset(tables))
        self.assertTrue(
            {"idx_chunks_mode", "idx_chunks_doc", "idx_rate_limit_created"}.issubset(indexes)
        )
        self.assertEqual(str(journal_mode).lower(), "wal")
        self.assertEqual(int(fk_enabled), 1)

    def test_existing_db_schema_compatibility_preserves_data(self) -> None:
        with tempfile.TemporaryDirectory() as legacy_dir:
            legacy_db = Path(legacy_dir) / "legacy_vault.db"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    full_text TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE chunks (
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
                CREATE INDEX idx_chunks_mode ON chunks(mode);
                CREATE INDEX idx_chunks_doc ON chunks(doc_id);
                CREATE TABLE rate_limit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX idx_rate_limit_created ON rate_limit_logs(created_at);
                """
            )
            now = time.time()
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("legacy123", "knowledge", "Guide.pdf", 2, 1, "Legacy text", now),
            )
            conn.execute(
                "INSERT INTO chunks (doc_id, mode, filename, page_num, chunk_index, content, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("legacy123", "knowledge", "Guide.pdf", 1, 0, "Legacy chunk", _dummy_blob()),
            )
            conn.execute(
                "INSERT INTO rate_limit_logs (client_id, mode, created_at) VALUES (?, ?, ?)",
                ("127.0.0.1", "knowledge", now),
            )
            conn.commit()
            conn.close()

            settings.db_path = legacy_db
            init_db()

            docs = list_documents("knowledge")
            chunks = get_mode_chunks("knowledge")
            full_docs = get_all_documents_with_text("knowledge")
            status = get_quota_status()

            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["id"], "legacy123")
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["content"], "Legacy chunk")
            self.assertEqual(full_docs[0]["full_text"], "Legacy text")
            self.assertEqual(status.used, 1)

    def test_cascade_delete_removes_document_and_chunks(self) -> None:
        now = time.time()
        insert_document("doc_a", "study", "Notes.pdf", 2, 2, "full text", now)
        insert_chunks(
            [
                ("doc_a", "study", "Notes.pdf", 1, 0, "chunk 1", _dummy_blob()),
                ("doc_a", "study", "Notes.pdf", 2, 1, "chunk 2", _dummy_blob()),
            ]
        )
        self.assertEqual(len(get_mode_chunks("study")), 2)

        deleted = delete_document("doc_a")
        self.assertTrue(deleted)
        self.assertEqual(list_documents("study"), [])
        self.assertEqual(get_mode_chunks("study"), [])

    def test_mode_scoped_delete_document_prevents_cross_mode_delete(self) -> None:
        now = time.time()
        insert_document("doc_k", "knowledge", "SOP.pdf", 1, 1, "sop text", now)
        insert_chunks([("doc_k", "knowledge", "SOP.pdf", 1, 0, "sop chunk", _dummy_blob())])

        insert_document("doc_s", "study", "Math.pdf", 1, 1, "math text", now)
        insert_chunks([("doc_s", "study", "Math.pdf", 1, 0, "math chunk", _dummy_blob())])

        # Attempting to delete a knowledge document via study mode must fail
        cross_deleted = delete_document("doc_k", mode="study")
        self.assertFalse(cross_deleted)
        self.assertEqual(len(list_documents("knowledge")), 1)
        self.assertEqual(len(get_mode_chunks("knowledge")), 1)

        # Deleting with matching mode succeeds
        same_deleted = delete_document("doc_k", mode="knowledge")
        self.assertTrue(same_deleted)
        self.assertEqual(list_documents("knowledge"), [])
        self.assertEqual(get_mode_chunks("knowledge"), [])

        # Backward compatibility: mode=None deletes regardless of mode
        compat_deleted = delete_document("doc_s")
        self.assertTrue(compat_deleted)
        self.assertEqual(list_documents("study"), [])

    def test_clear_mode_documents_isolates_modes(self) -> None:
        now = time.time()
        insert_document("s1", "study", "A.pdf", 1, 1, "a", now)
        insert_document("s2", "study", "B.pdf", 1, 1, "b", now)
        insert_document("r1", "resume", "C.pdf", 1, 1, "c", now)
        insert_chunks(
            [
                ("s1", "study", "A.pdf", 1, 0, "ca", _dummy_blob()),
                ("s2", "study", "B.pdf", 1, 0, "cb", _dummy_blob()),
                ("r1", "resume", "C.pdf", 1, 0, "cc", _dummy_blob()),
            ]
        )

        cleared = clear_mode_documents("study")
        self.assertEqual(cleared, 2)
        self.assertEqual(list_documents("study"), [])
        self.assertEqual(get_mode_chunks("study"), [])
        self.assertEqual(len(list_documents("resume")), 1)
        self.assertEqual(len(get_mode_chunks("resume")), 1)


class TestRateLimiter(IsolatedVaultTestCase):
    """Tests for sliding-window rate limiter, non-destructive status, and concurrency."""

    def test_sliding_window_five_per_600s(self) -> None:
        initial = get_quota_status()
        self.assertTrue(initial.allowed)
        self.assertEqual(initial.limit, 5)
        self.assertEqual(initial.used, 0)
        self.assertEqual(initial.remaining, 5)
        self.assertEqual(initial.reset_in_seconds, 0)

        for i in range(1, 6):
            st = consume_quota("127.0.0.1", "study")
            self.assertTrue(st.allowed)
            self.assertEqual(st.used, i)
            self.assertEqual(st.remaining, 5 - i)
            if i < 5:
                self.assertEqual(st.reset_in_seconds, 0)
            else:
                self.assertGreater(st.reset_in_seconds, 0)

        blocked = consume_quota("127.0.0.1", "knowledge")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.used, 5)
        self.assertEqual(blocked.remaining, 0)
        self.assertGreaterEqual(blocked.reset_in_seconds, 1)

    def test_window_expiry_frees_quota(self) -> None:
        now = time.time()
        expired_ts = now - settings.rate_limit_window_seconds - 10
        with get_conn() as conn:
            for _ in range(5):
                conn.execute(
                    "INSERT INTO rate_limit_logs (client_id, mode, created_at) VALUES (?, ?, ?)",
                    ("127.0.0.1", "study", expired_ts),
                )
            conn.execute(
                "INSERT INTO rate_limit_logs (client_id, mode, created_at) VALUES (?, ?, ?)",
                ("127.0.0.1", "study", now - 5),
            )

        status = get_quota_status()
        self.assertTrue(status.allowed)
        self.assertEqual(status.used, 1)
        self.assertEqual(status.remaining, 4)

        after = consume_quota("127.0.0.1", "resume")
        self.assertTrue(after.allowed)
        self.assertEqual(after.used, 2)
        self.assertEqual(after.remaining, 3)

    def test_get_quota_status_is_non_destructive(self) -> None:
        expired_ts = time.time() - settings.rate_limit_window_seconds - 50
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO rate_limit_logs (client_id, mode, created_at) VALUES (?, ?, ?)",
                ("127.0.0.1", "study", expired_ts),
            )

        status = get_quota_status()
        self.assertTrue(status.allowed)
        self.assertEqual(status.used, 0)

        # Verify expired row was NOT deleted by a read-only status check
        with get_conn() as conn:
            row_count = conn.execute("SELECT COUNT(*) FROM rate_limit_logs").fetchone()[0]
        self.assertEqual(row_count, 1)

    def test_concurrent_consume_quota_enforces_strict_atomic_limit(self) -> None:
        # Fill up to limit - 1 = 4
        for _ in range(settings.rate_limit_max_requests - 1):
            st = consume_quota("127.0.0.1", "study")
            self.assertTrue(st.allowed)

        worker_count = 10
        barrier = threading.Barrier(worker_count)
        results = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            barrier.wait()
            res = consume_quota(f"client-{idx}", "study")
            with lock:
                results.append(res)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(worker_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        allowed_count = sum(1 for r in results if r.allowed)
        denied_count = sum(1 for r in results if not r.allowed)

        self.assertEqual(allowed_count, 1)
        self.assertEqual(denied_count, worker_count - 1)

        with get_conn() as conn:
            total_rows = conn.execute("SELECT COUNT(*) FROM rate_limit_logs").fetchone()[0]
        self.assertEqual(total_rows, settings.rate_limit_max_requests)

    def test_429_exception_detail_and_quota_payload(self) -> None:
        for _ in range(settings.rate_limit_max_requests):
            consume_quota("127.0.0.1", "study")

        fake_request = MagicMock()
        fake_request.headers = {}
        fake_request.client.host = "127.0.0.1"

        with self.assertRaises(HTTPException) as ctx:
            _enforce_rate_limit(fake_request, mode="study")

        self.assertEqual(ctx.exception.status_code, 429)
        detail = ctx.exception.detail
        self.assertIsInstance(detail, dict)
        self.assertIn("message", detail)
        self.assertIn("quota", detail)
        quota = detail["quota"]
        self.assertFalse(quota["allowed"])
        self.assertEqual(quota["limit"], 5)
        self.assertEqual(quota["used"], 5)
        self.assertEqual(quota["remaining"], 0)
        self.assertGreaterEqual(quota["reset_in_seconds"], 1)


if __name__ == "__main__":
    unittest.main()
