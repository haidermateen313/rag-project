"""Black-box FastAPI endpoint integration tests using TestClient and isolated temp SQLite DBs."""

import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from tests import (
    DeterministicEmbeddings,
    IsolatedVaultTestCase,
    make_encrypted_pdf_bytes,
    make_fake_llm,
    make_pdf_bytes,
)


class TestApiEndpoints(IsolatedVaultTestCase):
    """Integration tests across page, system, document, and 3-mode query endpoints."""

    def setUp(self) -> None:
        super().setUp()
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        super().tearDown()

    def test_page_routes_health_and_quota(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("text/html", r_home.headers.get("content-type", ""))

        r_app = self.client.get("/app")
        self.assertEqual(r_app.status_code, 200)
        self.assertIn("text/html", r_app.headers.get("content-type", ""))

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json(), {"status": "ok"})

        r_quota = self.client.get("/api/quota")
        self.assertEqual(r_quota.status_code, 200)
        quota = r_quota.json()["quota"]
        self.assertEqual(quota["allowed"], True)
        self.assertEqual(quota["limit"], 5)
        self.assertEqual(quota["used"], 0)
        self.assertEqual(quota["remaining"], 5)
        self.assertEqual(quota["reset_in_seconds"], 0)

    def test_document_list_upload_cross_mode_delete_and_clear(self) -> None:
        # Invalid mode returns 400
        self.assertEqual(self.client.get("/api/documents/invalid").status_code, 400)
        self.assertEqual(
            self.client.delete("/api/documents/invalid/abc").status_code, 400
        )
        self.assertEqual(self.client.delete("/api/documents/invalid").status_code, 400)
        self.assertEqual(
            self.client.post(
                "/api/documents/invalid/upload",
                files=[("files", ("a.pdf", b"%PDF-1.4", "application/pdf"))],
            ).status_code,
            400,
        )

        # Empty list
        r_empty = self.client.get("/api/documents/knowledge")
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json(), {"documents": []})

        # Invalid uploads return 400 with structured errors list
        r_non_pdf = self.client.post(
            "/api/documents/study/upload",
            files=[("files", ("notes.txt", b"plain text", "text/plain"))],
        )
        self.assertEqual(r_non_pdf.status_code, 400)
        body_non_pdf = r_non_pdf.json()
        self.assertEqual(body_non_pdf["total_uploaded"], 0)
        self.assertEqual(len(body_non_pdf["errors"]), 1)
        self.assertEqual(body_non_pdf["errors"][0]["filename"], "notes.txt")

        r_corrupt = self.client.post(
            "/api/documents/study/upload",
            files=[("files", ("broken.pdf", b"not a real pdf", "application/pdf"))],
        )
        self.assertEqual(r_corrupt.status_code, 400)
        self.assertEqual(len(r_corrupt.json()["errors"]), 1)

        r_encrypted = self.client.post(
            "/api/documents/study/upload",
            files=[("files", ("locked.pdf", make_encrypted_pdf_bytes(), "application/pdf"))],
        )
        self.assertEqual(r_encrypted.status_code, 400)
        self.assertEqual(len(r_encrypted.json()["errors"]), 1)

        # Valid upload to knowledge mode
        fake_emb = DeterministicEmbeddings(dim=8)
        pdf_bytes = make_pdf_bytes(["Kubernetes deployment guide page 1."])
        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            r_up = self.client.post(
                "/api/documents/knowledge/upload",
                files=[("files", ("DeployGuide.pdf", pdf_bytes, "application/pdf"))],
            )
        self.assertEqual(r_up.status_code, 200)
        up_json = r_up.json()
        self.assertEqual(up_json["total_uploaded"], 1)
        self.assertEqual(up_json["errors"], [])
        doc_id = up_json["uploaded"][0]["id"]
        self.assertEqual(up_json["uploaded"][0]["mode"], "knowledge")

        # Cross-mode delete must return 404 and leave knowledge document intact
        r_cross = self.client.delete(f"/api/documents/study/{doc_id}")
        self.assertEqual(r_cross.status_code, 404)
        self.assertEqual(len(self.client.get("/api/documents/knowledge").json()["documents"]), 1)

        # Same-mode delete succeeds with 200
        r_del = self.client.delete(f"/api/documents/knowledge/{doc_id}")
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(r_del.json(), {"deleted": True, "id": doc_id})
        self.assertEqual(self.client.get("/api/documents/knowledge").json()["documents"], [])

        # Upload two files and test clear mode
        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            self.client.post(
                "/api/documents/study/upload",
                files=[
                    ("files", ("A.pdf", make_pdf_bytes(["Study A"]), "application/pdf")),
                    ("files", ("B.pdf", make_pdf_bytes(["Study B"]), "application/pdf")),
                ],
            )
        r_clear = self.client.delete("/api/documents/study")
        self.assertEqual(r_clear.status_code, 200)
        self.assertEqual(r_clear.json(), {"cleared": 2})

    def test_query_validation_422_does_not_burn_quota(self) -> None:
        # Whitespace-only & 1-char validation on study, knowledge, resumes
        for endpoint in ("/api/study/ask", "/api/knowledge/ask"):
            self.assertEqual(
                self.client.post(endpoint, json={"question": "   "}).status_code, 422
            )
            self.assertEqual(
                self.client.post(endpoint, json={"question": "a"}).status_code, 422
            )

        self.assertEqual(
            self.client.post(
                "/api/resumes/rank", json={"query": "   ", "skills": [], "top_n": 4}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/resumes/rank", json={"query": "x", "skills": [], "top_n": 4}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/resumes/rank",
                json={"query": "Python engineer", "skills": [], "top_n": 0},
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/resumes/rank",
                json={"query": "Python engineer", "skills": [], "top_n": 21},
            ).status_code,
            422,
        )

        # Quota must still be 0 used after all 422 validation rejections
        quota = self.client.get("/api/quota").json()["quota"]
        self.assertEqual(quota["used"], 0)
        self.assertEqual(quota["remaining"], 5)

    def test_study_knowledge_resume_happy_paths_and_429_rate_limit(self) -> None:
        fake_emb = DeterministicEmbeddings(dim=8)
        with patch("backend.rag_engine.get_embeddings", return_value=fake_emb):
            self.client.post(
                "/api/documents/study/upload",
                files=[("files", ("Calc.pdf", make_pdf_bytes(["Derivative rule on page 1."]), "application/pdf"))],
            )
            self.client.post(
                "/api/documents/knowledge/upload",
                files=[("files", ("Ops.pdf", make_pdf_bytes(["Health check runs on /api/health."]), "application/pdf"))],
            )
            self.client.post(
                "/api/documents/resume/upload",
                files=[
                    ("files", ("Jane.pdf", make_pdf_bytes(["Jane Doe: Python, LangGraph, CI/CD, Git"]), "application/pdf"))
                ],
            )

        study_llm = make_fake_llm("Power rule derivative [Calc.pdf, Page 1].")
        know_llm = make_fake_llm("Check /api/health [Ops.pdf, Page 1].")
        resume_payload = json.dumps(
            {
                "candidates": [
                    {
                        "filename": "Jane.pdf",
                        "match_score": 94,
                        "matched_skills": ["Python", "LangGraph", "CI/CD", "Git"],
                        "missing_skills": [],
                        "summary": "Matches all requested skills.",
                        "evidence": "Python, LangGraph, CI/CD, Git",
                    }
                ]
            }
        )
        resume_llm = make_fake_llm(resume_payload)

        # Query 1: Study
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.study.get_llm", return_value=study_llm),
        ):
            r1 = self.client.post("/api/study/ask", json={"question": "Explain derivatives"})
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertIn("Power rule", d1["answer"])
        self.assertEqual(len(d1["citations"]), 1)
        self.assertEqual(d1["quota"]["used"], 1)
        self.assertEqual(d1["quota"]["remaining"], 4)

        # Query 2: Knowledge
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.knowledge.get_llm", return_value=know_llm),
        ):
            r2 = self.client.post("/api/knowledge/ask", json={"question": "Where is health check?"})
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertIn("/api/health", d2["answer"])
        self.assertEqual(d2["quota"]["used"], 2)
        self.assertEqual(d2["quota"]["remaining"], 3)

        # Query 3: Resume Rank
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.resume.get_llm", return_value=resume_llm),
        ):
            r3 = self.client.post(
                "/api/resumes/rank",
                json={
                    "query": "Select Python LangGraph engineers",
                    "skills": ["Python", "LangGraph", "CI/CD", "Git"],
                    "top_n": 2,
                },
            )
        self.assertEqual(r3.status_code, 200)
        d3 = r3.json()
        self.assertEqual(d3["total_resumes_scanned"], 1)
        self.assertEqual(d3["shortlisted_count"], 1)
        self.assertEqual(d3["candidates"][0]["filename"], "Jane.pdf")
        self.assertEqual(d3["quota"]["used"], 3)
        self.assertEqual(d3["quota"]["remaining"], 2)

        # Queries 4 & 5 exhaust the 5-query limit
        with (
            patch("backend.rag_engine.get_embeddings", return_value=fake_emb),
            patch("backend.modes.study.get_llm", return_value=study_llm),
        ):
            self.assertEqual(
                self.client.post("/api/study/ask", json={"question": "Query 4"}).status_code,
                200,
            )
            self.assertEqual(
                self.client.post("/api/study/ask", json={"question": "Query 5"}).status_code,
                200,
            )

        # Query 6 hits 429 with structured detail + quota
        r6 = self.client.post("/api/resumes/rank", json={"query": "Query 6", "skills": [], "top_n": 2})
        self.assertEqual(r6.status_code, 429)
        detail = r6.json()["detail"]
        self.assertIn("message", detail)
        self.assertIn("quota", detail)
        self.assertFalse(detail["quota"]["allowed"])
        self.assertEqual(detail["quota"]["used"], 5)
        self.assertEqual(detail["quota"]["remaining"], 0)
        self.assertGreaterEqual(detail["quota"]["reset_in_seconds"], 1)


if __name__ == "__main__":
    unittest.main()
