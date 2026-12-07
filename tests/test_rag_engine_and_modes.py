"""Tests for RAG engine (PDF parsing, atomic persistence, vectors, retriever) and study/knowledge/resume modes."""

import array
import json
import math
import time
import unittest
from unittest.mock import patch

from backend.database import (
    get_conn,
    get_mode_chunks,
    insert_chunks,
    insert_document,
    list_documents,
)
from backend.modes.knowledge import ask_knowledge
from backend.modes.resume import _extract_query_terms, rank_resumes
from backend.modes.study import ask_study
from backend.rag_engine import (
    SQLiteVectorRetriever,
    _blob_to_array,
    _cosine_sim,
    _normalize_vector,
    extract_pdf_documents,
    ingest_pdf,
)
from tests import (
    DeterministicEmbeddings,
    IsolatedVaultTestCase,
    make_blank_pdf_bytes,
    make_encrypted_pdf_bytes,
    make_fake_llm,
    make_pdf_bytes,
)


class TestRagEngine(IsolatedVaultTestCase):
    """Tests for PDF extraction, atomic ingestion, vector math, and SQLiteVectorRetriever."""

    def test_extract_pdf_documents_preserves_page_numbering(self) -> None:
        pdf_bytes = make_pdf_bytes(
            [
                "Page one covers gradient descent fundamentals.",
                "",
                "Page three explains backpropagation chains.",
            ]
        )
        docs = extract_pdf_documents("ml_notes.pdf", pdf_bytes)
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["filename"], "ml_notes.pdf")
        self.assertEqual(docs[0].metadata["page_num"], 1)
        self.assertIn("gradient descent", docs[0].page_content)

        self.assertEqual(docs[1].metadata["filename"], "ml_notes.pdf")
        self.assertEqual(docs[1].metadata["page_num"], 3)
        self.assertIn("backpropagation", docs[1].page_content)

    def test_rejects_empty_corrupt_blank_and_encrypted_pdfs_with_value_error(self) -> None:
        with self.assertRaises(ValueError) as empty_ctx:
            ingest_pdf("study", "empty.pdf", b"")
        self.assertTrue(str(empty_ctx.exception))

        with self.assertRaises(ValueError) as corrupt_ctx:
            ingest_pdf("study", "corrupt.pdf", b"This is definitely not a valid PDF payload")
        self.assertNotIn("Traceback", str(corrupt_ctx.exception))

        encrypted_bytes = make_encrypted_pdf_bytes("topsecret")
        with self.assertRaises(ValueError) as enc_ctx:
            ingest_pdf("study", "locked.pdf", encrypted_bytes)
        self.assertTrue(str(enc_ctx.exception))

        blank_bytes = make_blank_pdf_bytes(2)
        with self.assertRaises(ValueError) as blank_ctx:
            ingest_pdf("study", "blank.pdf", blank_bytes)
        self.assertIn("No readable text", str(blank_ctx.exception))

    def test_atomic_document_and_chunks_insertion_leaves_no_orphans_on_failure(self) -> None:
        pdf_bytes = make_pdf_bytes(["Atomic transaction test content for chunking."])
        fake_emb = DeterministicEmbeddings(dim=8)

        # Case 1: Embedding failure before persistence
        with patch("backend.rag_engine.get_embeddings") as mock_get_emb:
            mock_get_emb.return_value.embed_documents.side_effect = RuntimeError("Embedding API down")
            with self.assertRaises(RuntimeError):
                ingest_pdf("study", "fail_emb.pdf", pdf_bytes)
        self.assertEqual(list_documents("study"), [])
        self.assertEqual(get_mode_chunks("study"), [])

        # Case 2: SQLite chunk-insert failure mid-transaction must roll back document row too
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TRIGGER fail_chunk_insert BEFORE INSERT ON chunks
                BEGIN
                    SELECT RAISE(ABORT, 'simulated chunk write error');
                END;
                """
            )

        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            with self.assertRaises(Exception):
                ingest_pdf("study", "atomic_fail.pdf", pdf_bytes)

        self.assertEqual(list_documents("study"), [])
        self.assertEqual(get_mode_chunks("study"), [])

    def test_vector_normalization_blob_roundtrip_and_integrity_checks(self) -> None:
        vec = _normalize_vector([3.0, 4.0, 0.0, 0.0])
        self.assertEqual(len(vec), 4)
        norm = math.sqrt(sum(x * x for x in vec))
        self.assertAlmostEqual(norm, 1.0, places=5)
        self.assertAlmostEqual(vec[0], 0.6, places=5)
        self.assertAlmostEqual(vec[1], 0.8, places=5)

        # Zero vector should not raise ZeroDivisionError
        zero_vec = _normalize_vector([0.0, 0.0, 0.0])
        self.assertEqual(list(zero_vec), [0.0, 0.0, 0.0])

        # BLOB round-trip
        blob = vec.tobytes()
        restored = _blob_to_array(blob)
        self.assertEqual(len(restored), 4)
        self.assertAlmostEqual(_cosine_sim(vec, restored), 1.0, places=5)

        # Corrupt BLOB (len % 4 != 0) raises ValueError
        with self.assertRaises(ValueError):
            _blob_to_array(b"\x01\x02\x03")

        # Dimension mismatch in _cosine_sim raises ValueError instead of silent truncation
        a = array.array("f", [1.0, 0.0])
        b = array.array("f", [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            _cosine_sim(a, b)

    def test_sqlite_vector_retriever_top_k_ordering_and_mode_isolation(self) -> None:
        now = time.time()
        insert_document("doc1", "study", "A.pdf", 2, 3, "text", now)
        insert_document("doc2", "knowledge", "K.pdf", 1, 1, "ktext", now)

        v_high = _normalize_vector([1.0, 0.0, 0.0, 0.0]).tobytes()
        v_mid = _normalize_vector([0.7, 0.7, 0.0, 0.0]).tobytes()
        v_low = _normalize_vector([0.0, 1.0, 0.0, 0.0]).tobytes()

        insert_chunks(
            [
                ("doc1", "study", "A.pdf", 1, 0, "Low match chunk", v_low),
                ("doc1", "study", "A.pdf", 2, 1, "High match chunk", v_high),
                ("doc1", "study", "A.pdf", 2, 2, "Mid match chunk", v_mid),
                ("doc2", "knowledge", "K.pdf", 1, 0, "Wrong mode high match", v_high),
            ]
        )

        fake_emb = DeterministicEmbeddings(dim=4, fixed_vector=[1.0, 0.0, 0.0, 0.0])
        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            retriever = SQLiteVectorRetriever(mode="study", top_k=2)
            results = retriever.invoke("query")

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].page_content, "High match chunk")
        self.assertEqual(results[1].page_content, "Mid match chunk")
        self.assertGreater(results[0].metadata["score"], results[1].metadata["score"])
        self.assertEqual(results[0].metadata["page_num"], 2)


class TestStudyAndKnowledgeModes(IsolatedVaultTestCase):
    """Tests for Study Studio and Knowledge Base modes."""

    def test_empty_mode_responses(self) -> None:
        study_res = ask_study("What is dynamic programming?")
        self.assertEqual(study_res["citations"], [])
        self.assertIn("No study PDFs", study_res["answer"])

        know_res = ask_knowledge("What is the rollback procedure?")
        self.assertEqual(know_res["citations"], [])
        self.assertIn("No documentation PDFs", know_res["answer"])

    def test_page_cited_qa_and_structured_ai_message_blocks(self) -> None:
        fake_emb = DeterministicEmbeddings(dim=8)
        study_pdf = make_pdf_bytes(
            [
                "Chapter 1 defines memoization as top-down caching.",
                "Chapter 2 defines tabulation as bottom-up dynamic programming.",
            ]
        )
        knowledge_pdf = make_pdf_bytes(
            [
                "Deployment Step 1: Run database migrations before starting uvicorn.",
                "Rollback Step 2: Restore previous container tag and verify /api/health.",
            ]
        )

        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            ingest_pdf("study", "Algorithms.pdf", study_pdf)
            ingest_pdf("knowledge", "Runbook.pdf", knowledge_pdf)

        # Study mode with string AIMessage
        study_llm = make_fake_llm("Tabulation builds solutions bottom-up [Algorithms.pdf, Page 2].")
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.study.get_llm", return_value=study_llm),
        ):
            study_res = ask_study("Explain tabulation")

        self.assertIn("Tabulation", study_res["answer"])
        self.assertGreaterEqual(len(study_res["citations"]), 1)
        self.assertEqual(study_res["citations"][0]["filename"], "Algorithms.pdf")
        self.assertIn(study_res["citations"][0]["page_num"], (1, 2))

        # Knowledge mode with structured AIMessage content blocks (langchain-google-genai 4.x style)
        structured_llm = make_fake_llm(
            [
                {"type": "text", "text": "Run migrations first [Runbook.pdf, Page 1]. "},
                {"type": "text", "text": "Verify /api/health on rollback [Runbook.pdf, Page 2]."},
            ]
        )
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.knowledge.get_llm", return_value=structured_llm),
        ):
            know_res = ask_knowledge("How do we deploy and roll back?")

        self.assertIn("Run migrations first", know_res["answer"])
        self.assertIn("Verify /api/health", know_res["answer"])
        self.assertGreaterEqual(len(know_res["citations"]), 1)
        self.assertEqual(know_res["citations"][0]["filename"], "Runbook.pdf")


class TestResumeMode(IsolatedVaultTestCase):
    """Tests for Talent Radar resume skill extraction, boundary matching, and JSON fallback."""

    def test_extract_query_terms_strips_trailing_punctuation_and_preserves_tech_names(self) -> None:
        query = "Select top resumes with C++, C#, .NET, Node.js, CI/CD, and Git."
        terms = _extract_query_terms(query, [])
        self.assertIn("C++", terms)
        self.assertIn("C#", terms)
        self.assertIn(".NET", terms)
        self.assertIn("Node.js", terms)
        self.assertIn("CI/CD", terms)
        self.assertIn("Git", terms)
        self.assertNotIn("Git.", terms)

    def test_empty_resume_pool_includes_shortlisted_count_zero(self) -> None:
        res = rank_resumes(query="Find Python developers", skills=["Python"], top_n=4)
        self.assertEqual(res["candidates"], [])
        self.assertEqual(res["total_resumes_scanned"], 0)
        self.assertEqual(res["shortlisted_count"], 0)

    def test_boundary_aware_skill_matching_avoids_substring_false_positives(self) -> None:
        # Equal embeddings so ranking & matched_skills depend strictly on keyword matching
        fake_emb = DeterministicEmbeddings(dim=8, fixed_vector=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        false_pos_pdf = make_pdf_bytes(
            [
                "Senior Frontend Engineer. Built digital algorithms in JavaScript. "
                "Worked at GoDaddy on cargo logistics and R&D portals."
            ]
        )
        true_match_pdf = make_pdf_bytes(
            [
                "Principal Systems & ML Engineer. Core stack: C, R, Go, AI, Git, Java, "
                "C++, .NET, Node.js, and CI/CD pipelines."
            ]
        )

        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            ingest_pdf("resume", "false_positive.pdf", false_pos_pdf)
            ingest_pdf("resume", "true_match.pdf", true_match_pdf)

        # Force deterministic fallback so we inspect exact Stage 1B matched_skills & missing_skills
        malformed_llm = make_fake_llm("Not valid JSON at all")
        skills = ["C", "R", "Go", "AI", "Git", "Java"]

        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.resume.get_llm", return_value=malformed_llm),
        ):
            res = rank_resumes(query="Find engineers", skills=skills, top_n=2)

        self.assertEqual(res["total_resumes_scanned"], 2)
        self.assertEqual(res["shortlisted_count"], 2)
        self.assertEqual(len(res["candidates"]), 2)

        top = res["candidates"][0]
        second = res["candidates"][1]
        self.assertEqual(top["filename"], "true_match.pdf")
        self.assertEqual(set(top["matched_skills"]), set(skills))
        self.assertEqual(top["missing_skills"], [])

        self.assertEqual(second["filename"], "false_positive.pdf")
        self.assertEqual(second["matched_skills"], [])
        self.assertEqual(set(second["missing_skills"]), set(skills))

    def test_stage_hybrid_ranking_and_fenced_or_prose_json_parsing(self) -> None:
        fake_emb = DeterministicEmbeddings(dim=8)
        r1 = make_pdf_bytes(["Alice: Python, LangGraph, CI/CD, Git experience building agents."])
        r2 = make_pdf_bytes(["Bob: Java, Spring Boot, SQL experience."])

        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            ingest_pdf("resume", "Alice.pdf", r1)
            ingest_pdf("resume", "Bob.pdf", r2)

        payload = {
            "candidates": [
                {
                    "filename": "Alice.pdf",
                    "match_score": 95,
                    "matched_skills": ["Python", "LangGraph", "CI/CD", "Git"],
                    "missing_skills": [],
                    "summary": "Strong match across all requested technologies.",
                    "evidence": "Python, LangGraph, CI/CD, Git experience building agents.",
                }
            ]
        }

        # Variant A: bare markdown code fence (without 'json' tag) + prose around it
        fenced_response = f"Here is the shortlisted ranking:\n```\n{json.dumps(payload)}\n```\nDone."
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.resume.get_llm", return_value=make_fake_llm(fenced_response)),
        ):
            res_fenced = rank_resumes("Python LangGraph CI/CD Git", top_n=1)

        self.assertEqual(res_fenced["total_resumes_scanned"], 2)
        self.assertEqual(res_fenced["shortlisted_count"], 2)
        self.assertEqual(len(res_fenced["candidates"]), 1)
        self.assertEqual(res_fenced["candidates"][0]["filename"], "Alice.pdf")
        self.assertEqual(res_fenced["candidates"][0]["match_score"], 95)

        # Variant B: structured AIMessage content blocks with prose-wrapped JSON
        block_llm = make_fake_llm(
            [{"type": "text", "text": f"Result:\n{json.dumps(payload)}"}]
        )
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.resume.get_llm", return_value=block_llm),
        ):
            res_blocks = rank_resumes("Python LangGraph", top_n=1)

        self.assertEqual(res_blocks["candidates"][0]["filename"], "Alice.pdf")


if __name__ == "__main__":
    unittest.main()
