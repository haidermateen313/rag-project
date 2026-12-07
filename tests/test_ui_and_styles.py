"""Static CSS/HTML/JS audit and headless Chrome/Edge CDP rendered browser tests (1440x900 & 375x812)."""

import asyncio
import base64
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets

from backend.config import BASE_DIR, settings
from backend.database import init_db, insert_chunks, insert_document
from backend.rag_engine import _normalize_vector

FRONTEND_DIR = BASE_DIR / "frontend"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

GRADIENT_RE = re.compile(
    r"(?:repeating-)?(?:linear|radial|conic)-gradient\s*\(",
    re.IGNORECASE,
)
KEYFRAMES_RE = re.compile(r"@keyframes\b", re.IGNORECASE)
CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
CSS_ANIMATION_RE = re.compile(
    r"(?:^|[;\s{])animation(?:-name)?\s*:(?!\s*none\b)",
    re.IGNORECASE | re.MULTILINE,
)


def _find_browser_binary() -> Path:
    if CHROME_PATH.exists():
        return CHROME_PATH
    if EDGE_PATH.exists():
        return EDGE_PATH
    raise FileNotFoundError(
        f"Neither Chrome ({CHROME_PATH}) nor Edge ({EDGE_PATH}) was found."
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class CDPClient:
    """Minimal async Chrome DevTools Protocol client over websockets."""

    def __init__(self, ws_url: str, base_url: str) -> None:
        self.ws_url = ws_url
        self.base_url = base_url
        self.ws = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._load_event = asyncio.Event()

        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.failed_requests: list[dict[str, Any]] = []
        self._req_urls: dict[str, str] = {}
        self.routes: dict[str, tuple[int, dict[str, Any]]] = {}

    async def connect(self) -> None:
        self.ws = await websockets.connect(self.ws_url, max_size=16 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call("Network.enable")
        await self.call("DOM.enable")
        await self.call(
            "Fetch.enable",
            {
                "patterns": [
                    {
                        "urlPattern": f"{self.base_url}/api/*",
                        "requestStage": "Request",
                    }
                ]
            },
        )

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        if self.ws:
            await self.ws.close()

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        assert self.ws is not None
        self._next_id += 1
        cmd_id = self._next_id
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._pending[cmd_id] = fut
        payload = {"id": cmd_id, "method": method, "params": params or {}}
        await self.ws.send(json.dumps(payload))
        return await asyncio.wait_for(fut, timeout=15.0)

    async def _read_loop(self) -> None:
        assert self.ws is not None
        async for raw in self.ws:
            msg = json.loads(raw)
            if "id" in msg:
                fut = self._pending.pop(msg["id"], None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(str(msg["error"])))
                    else:
                        fut.set_result(msg.get("result", {}))
                continue

            method = msg.get("method")
            params = msg.get("params", {})

            if method == "Page.loadEventFired":
                self._load_event.set()
            elif method == "Runtime.exceptionThrown":
                details = params.get("exceptionDetails", {})
                text = details.get("text") or ""
                exc = details.get("exception", {})
                desc = exc.get("description") or exc.get("value") or text
                self.page_errors.append(str(desc))
            elif method == "Runtime.consoleAPICalled":
                if params.get("type") == "error":
                    args = params.get("args", [])
                    rendered = " ".join(
                        str(a.get("value") or a.get("description") or "") for a in args
                    )
                    self.console_errors.append(rendered.strip() or "console.error")
            elif method == "Network.requestWillBeSent":
                req_id = params.get("requestId", "")
                url = params.get("request", {}).get("url", "")
                self._req_urls[req_id] = url
            elif method == "Network.responseReceived":
                resp = params.get("response", {})
                url = resp.get("url", "")
                status = int(resp.get("status", 200))
                if url.startswith(self.base_url) and status >= 400:
                    self.failed_requests.append({"url": url, "status": status})
            elif method == "Network.loadingFailed":
                req_id = params.get("requestId", "")
                url = self._req_urls.get(req_id, "")
                if url.startswith(self.base_url) and not params.get("canceled"):
                    self.failed_requests.append(
                        {"url": url, "error": params.get("errorText", "loadingFailed")}
                    )
            elif method == "Fetch.requestPaused":
                asyncio.create_task(self._handle_fetch_paused(params))

    async def _handle_fetch_paused(self, params: dict[str, Any]) -> None:
        request_id = params["requestId"]
        url = params.get("request", {}).get("url", "")
        path = urlparse(url).path
        if path in self.routes:
            status_code, body_obj = self.routes[path]
            encoded = base64.b64encode(json.dumps(body_obj).encode("utf-8")).decode("ascii")
            try:
                await self.call(
                    "Fetch.fulfillRequest",
                    {
                        "requestId": request_id,
                        "responseCode": status_code,
                        "responseHeaders": [
                            {"name": "Content-Type", "value": "application/json"}
                        ],
                        "body": encoded,
                    },
                )
            except Exception:
                pass
            return

        try:
            await self.call("Fetch.continueRequest", {"requestId": request_id})
        except Exception:
            pass

    def reset_errors(self) -> None:
        self.console_errors.clear()
        self.page_errors.clear()
        self.failed_requests.clear()

    async def set_viewport(self, width: int, height: int) -> None:
        await self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": width < 768,
            },
        )
        await asyncio.sleep(0.1)

    async def navigate(self, url: str) -> None:
        self._load_event.clear()
        await self.call("Page.navigate", {"url": url})
        await asyncio.wait_for(self._load_event.wait(), timeout=15.0)
        await asyncio.sleep(0.25)

    async def evaluate(self, expression: str) -> Any:
        res = await self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS evaluation error: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def wait_for(self, js_predicate: str, timeout: float = 8.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            val = await self.evaluate(js_predicate)
            if val:
                return val
            await asyncio.sleep(0.08)
        raise TimeoutError(f"Timed out waiting for: {js_predicate}")


class TestStaticFrontendAudit(unittest.TestCase):
    """Static source audit ensuring zero gradients and zero CSS animations."""

    def test_frontend_files_have_zero_gradients_and_zero_animations(self) -> None:
        files = [
            p
            for p in FRONTEND_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".css", ".html", ".js"}
        ]
        self.assertGreaterEqual(len(files), 6, "Expected HTML, CSS, and JS files in frontend/")

        violations: list[str] = []
        for path in files:
            rel = path.relative_to(BASE_DIR)
            raw = path.read_text(encoding="utf-8")

            if GRADIENT_RE.search(raw):
                violations.append(f"{rel}: contains forbidden gradient declaration")
            if KEYFRAMES_RE.search(raw):
                violations.append(f"{rel}: contains forbidden @keyframes rule")

            if path.suffix.lower() in {".css", ".html"}:
                stripped = CSS_COMMENT_RE.sub("", raw)
                if CSS_ANIMATION_RE.search(stripped):
                    violations.append(f"{rel}: contains forbidden CSS animation declaration")

        self.assertEqual(violations, [], f"Style violations found: {violations}")


class TestRenderedBrowserUI(unittest.TestCase):
    """Headless Chrome/Edge CDP verification across 1440x900 and 375x812 viewports."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.browser_exe = _find_browser_binary()
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmp_dir.name)
        cls.db_path = cls.tmp_path / "ui_test_vault.db"
        cls.upload_dir = cls.tmp_path / "uploads"
        cls.upload_dir.mkdir(parents=True, exist_ok=True)
        cls.browser_profile = cls.tmp_path / "browser_profile"
        cls.browser_profile.mkdir(parents=True, exist_ok=True)

        # Seed isolated SQLite database with one study doc and one resume doc
        orig_db = settings.db_path
        orig_up = settings.upload_dir
        try:
            settings.db_path = cls.db_path
            settings.upload_dir = cls.upload_dir
            init_db()
            vec = _normalize_vector([1.0, 0.0, 0.0, 0.0]).tobytes()
            now = time.time()
            insert_document(
                "study_seed_1",
                "study",
                "Algorithms_Chapter_3_Notes.pdf",
                14,
                8,
                "Dynamic programming and memoization notes.",
                now,
            )
            insert_chunks(
                [
                    (
                        "study_seed_1",
                        "study",
                        "Algorithms_Chapter_3_Notes.pdf",
                        14,
                        0,
                        "Memoization caches recursive subproblem results.",
                        vec,
                    )
                ]
            )
            insert_document(
                "resume_seed_1",
                "resume",
                "Sarah_Chen_Senior_ML_Engineer.pdf",
                2,
                3,
                "Python, LangGraph, CI/CD, Git experience.",
                now,
            )
            insert_chunks(
                [
                    (
                        "resume_seed_1",
                        "resume",
                        "Sarah_Chen_Senior_ML_Engineer.pdf",
                        1,
                        0,
                        "Python, LangGraph, CI/CD, Git experience.",
                        vec,
                    )
                ]
            )
        finally:
            settings.db_path = orig_db
            settings.upload_dir = orig_up

        # Start Uvicorn on an ephemeral free port with isolated DB
        cls.app_port = _free_port()
        cls.base_url = f"http://127.0.0.1:{cls.app_port}"
        server_script = (
            "from pathlib import Path; "
            "import uvicorn, backend.config as cfg; "
            f"cfg.settings.db_path = Path(r'{cls.db_path}'); "
            f"cfg.settings.upload_dir = Path(r'{cls.upload_dir}'); "
            "import backend.main as m; "
            f"uvicorn.run(m.app, host='127.0.0.1', port={cls.app_port}, log_level='warning')"
        )
        cls.server_proc = subprocess.Popen(
            [sys.executable, "-c", server_script],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        # Wait for FastAPI health endpoint
        deadline = time.monotonic() + 35.0
        healthy = False
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"{cls.base_url}/api/health", timeout=1.0)
                if resp.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            if cls.server_proc.poll() is not None:
                err = cls.server_proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Uvicorn exited early: {err}")
            time.sleep(0.15)
        if not healthy:
            raise RuntimeError("Timed out waiting for test Uvicorn server.")

        # Launch headless Chrome/Edge with CDP on ephemeral port
        cls.cdp_port = _free_port()
        cls.browser_proc = subprocess.Popen(
            [
                str(cls.browser_exe),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--remote-debugging-port={cls.cdp_port}",
                f"--user-data-dir={cls.browser_profile}",
                "--window-size=1440,900",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        cls.ws_url = ""
        cdp_deadline = time.monotonic() + 15.0
        while time.monotonic() < cdp_deadline:
            try:
                targets = httpx.get(f"http://127.0.0.1:{cls.cdp_port}/json/list", timeout=1.0).json()
                for target in targets:
                    if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                        cls.ws_url = target["webSocketDebuggerUrl"]
                        break
                if cls.ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.15)
        if not cls.ws_url:
            raise RuntimeError("Timed out waiting for headless browser CDP WebSocket URL.")

    @classmethod
    def tearDownClass(cls) -> None:
        for proc_name in ("browser_proc", "server_proc"):
            proc = getattr(cls, proc_name, None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
        if hasattr(cls, "_tmp_dir"):
            shutil.rmtree(cls._tmp_dir.name, ignore_errors=True)
        super().tearDownClass()

    def _run_async(self, coro) -> Any:
        return asyncio.run(coro)

    async def _assert_layout_and_computed_styles(self, cdp: CDPClient, context_label: str) -> None:
        audit = await cdp.evaluate(
            """
            (() => {
              const vw = window.innerWidth;
              const docScrollWidth = document.documentElement.scrollWidth;
              const styleIssues = [];
              const clipped = [];
              const overlaps = [];

              const isVisible = (el) => {
                const st = getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return false;
                const r = el.getBoundingClientRect();
                return r.width > 0.5 && r.height > 0.5;
              };

              // 1. Computed style check on all visible elements
              for (const el of document.querySelectorAll('*')) {
                if (!isVisible(el)) continue;
                const st = getComputedStyle(el);
                if (st.backgroundImage && st.backgroundImage !== 'none' && /gradient\\(/i.test(st.backgroundImage)) {
                  styleIssues.push(`${el.tagName}.${el.className}: backgroundImage=${st.backgroundImage}`);
                }
                if (st.animationName && st.animationName !== 'none') {
                  styleIssues.push(`${el.tagName}.${el.className}: animationName=${st.animationName}`);
                }
              }

              // 2. Viewport clipping check on key interactive and card elements
              const keySelector = [
                'header a', '.seg-tab', '.btn', '.btn-clear', '.quota-pill',
                '.answer-card', '.citation-card', '.candidate-card', '.doc-item',
                '.tile', '.feature-card', '.spec-item', '.composer-card',
                '#skills-input', '#top-n-input', '#query-input', '#submit-btn'
              ].join(', ');
              for (const el of document.querySelectorAll(keySelector)) {
                if (!isVisible(el)) continue;
                const r = el.getBoundingClientRect();
                if (r.left < -1.5 || r.right > vw + 1.5) {
                  clipped.push(`${el.tagName}#${el.id}.${el.className}: left=${r.left.toFixed(1)}, right=${r.right.toFixed(1)}, vw=${vw}`);
                }
              }

              // 3. Pairwise overlap checks among sibling groups
              const checkGroupOverlap = (elements, label) => {
                const rects = Array.from(elements)
                  .filter(isVisible)
                  .map((el) => ({ el, r: el.getBoundingClientRect() }));
                for (let i = 0; i < rects.length; i++) {
                  for (let j = i + 1; j < rects.length; j++) {
                    const a = rects[i].r;
                    const b = rects[j].r;
                    const xOverlap = Math.min(a.right, b.right) - Math.max(a.left, b.left);
                    const yOverlap = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
                    if (xOverlap > 2 && yOverlap > 2) {
                      overlaps.push(`${label}: overlap (${xOverlap.toFixed(1)}x${yOverlap.toFixed(1)})`);
                    }
                  }
                }
              };

              checkGroupOverlap(document.querySelectorAll('.seg-tab'), 'seg-tabs');
              checkGroupOverlap(document.querySelectorAll('.citation-card'), 'citation-cards');
              checkGroupOverlap(document.querySelectorAll('.candidate-card'), 'candidate-cards');
              checkGroupOverlap(document.querySelectorAll('.doc-item'), 'doc-items');
              checkGroupOverlap(document.querySelectorAll('.tile'), 'landing-tiles');

              const header = document.querySelector('header');
              if (header) {
                const headerParts = header.querySelectorAll('.brand, .segmented-control, .nav-links, .quota-pill, .nav-right');
                // Check non-nested top-level header groups
                const topParts = Array.from(headerParts).filter(
                  (el) => !Array.from(headerParts).some((other) => other !== el && other.contains(el))
                );
                checkGroupOverlap(topParts, 'header-controls');
              }

              checkGroupOverlap(
                document.querySelectorAll('#skills-input, #top-n-input, #submit-btn'),
                'resume-form-controls'
              );

              return { vw, docScrollWidth, styleIssues, clipped, overlaps };
            })()
            """
        )
        self.assertLessEqual(
            audit["docScrollWidth"],
            audit["vw"],
            f"[{context_label}] Horizontal overflow: scrollWidth={audit['docScrollWidth']} > innerWidth={audit['vw']}",
        )
        self.assertEqual(audit["styleIssues"], [], f"[{context_label}] Computed style violations: {audit['styleIssues']}")
        self.assertEqual(audit["clipped"], [], f"[{context_label}] Clipped elements: {audit['clipped']}")
        self.assertEqual(audit["overlaps"], [], f"[{context_label}] Overlapping elements: {audit['overlaps']}")

    def test_rendered_ui_desktop_and_mobile_flows(self) -> None:
        async def run_suite() -> None:
            cdp = CDPClient(self.ws_url, self.base_url)
            await cdp.connect()
            try:
                # Stub only LLM-backed query routes so zero live Gemini calls are made
                cdp.routes["/api/study/ask"] = (
                    200,
                    {
                        "answer": "Memoization stores subproblem outputs top-down [Algorithms_Chapter_3_Notes.pdf, Page 14].",
                        "citations": [
                            {
                                "filename": "Algorithms_Chapter_3_Notes.pdf",
                                "page_num": 14,
                                "score": 0.91,
                                "excerpt": "Memoization caches recursive subproblem results to avoid redundant computation.",
                            },
                            {
                                "filename": "Dynamic_Programming_Supplement_2026_Edition.pdf",
                                "page_num": 4,
                                "score": 0.84,
                                "excerpt": "Tabulation fills a table bottom-up starting from base cases.",
                            },
                        ],
                        "quota": {
                            "allowed": True,
                            "limit": 5,
                            "used": 1,
                            "remaining": 4,
                            "reset_in_seconds": 0,
                        },
                    },
                )
                cdp.routes["/api/resumes/rank"] = (
                    200,
                    {
                        "candidates": [
                            {
                                "filename": "Sarah_Chen_Senior_ML_Engineer_Platform.pdf",
                                "match_score": 96,
                                "matched_skills": ["Python", "LangGraph", "CI/CD", "Git"],
                                "missing_skills": [],
                                "summary": "Extensive production experience building LangGraph agent workflows with automated CI/CD.",
                                "evidence": "Led Python & LangGraph orchestration platform serving 50k daily requests with GitHub Actions CI/CD.",
                            },
                            {
                                "filename": "Alex_Rivera_DevOps_Architect.pdf",
                                "match_score": 82,
                                "matched_skills": ["Python", "CI/CD", "Git"],
                                "missing_skills": ["LangGraph"],
                                "summary": "Strong infrastructure automation background in Python and GitOps pipelines.",
                                "evidence": "Built multi-region CI/CD pipelines and Python deployment tooling.",
                            },
                        ],
                        "total_resumes_scanned": 2,
                        "shortlisted_count": 2,
                        "quota": {
                            "allowed": True,
                            "limit": 5,
                            "used": 2,
                            "remaining": 3,
                            "reset_in_seconds": 0,
                        },
                    },
                )

                for vp_name, width, height in (
                    ("desktop-1440x900", 1440, 900),
                    ("mobile-375x812", 375, 812),
                ):
                    await cdp.set_viewport(width, height)

                    # (a) Landing page (/)
                    cdp.reset_errors()
                    await cdp.navigate(f"{self.base_url}/")
                    await cdp.wait_for(
                        "document.getElementById('landing-quota-text') && "
                        "document.getElementById('landing-quota-text').textContent !== 'Checking quota...'"
                    )
                    self.assertEqual(cdp.console_errors, [], f"[{vp_name} landing] console errors")
                    self.assertEqual(cdp.page_errors, [], f"[{vp_name} landing] page errors")
                    self.assertEqual(cdp.failed_requests, [], f"[{vp_name} landing] failed requests")
                    await self._assert_layout_and_computed_styles(cdp, f"{vp_name}:landing")

                    # (b) Workspace (/app) initial load, doc list, tabs, validation, upload error
                    cdp.reset_errors()
                    await cdp.navigate(f"{self.base_url}/app")
                    await cdp.wait_for(
                        "document.querySelectorAll('#doc-list .doc-item').length >= 1"
                    )

                    # Verify ARIA role="tab" & aria-selected & URL ?mode= sync
                    tab_info = await cdp.evaluate(
                        """
                        (() => {
                          const tabs = Array.from(document.querySelectorAll('.seg-tab'));
                          return tabs.map(t => ({
                            mode: t.dataset.mode,
                            role: t.getAttribute('role'),
                            selected: t.getAttribute('aria-selected'),
                          }));
                        })()
                        """
                    )
                    self.assertEqual(len(tab_info), 3)
                    for t in tab_info:
                        self.assertEqual(t["role"], "tab", f"[{vp_name}] tab missing role='tab'")
                    self.assertEqual(
                        [t["selected"] for t in tab_info],
                        ["true", "false", "false"],
                    )

                    # Switch to Resume tab
                    await cdp.evaluate(
                        "document.querySelector('.seg-tab[data-mode=\"resume\"]').click()"
                    )
                    await cdp.wait_for(
                        "new URLSearchParams(location.search).get('mode') === 'resume' && "
                        "getComputedStyle(document.getElementById('resume-controls')).display !== 'none' && "
                        "document.querySelectorAll('#doc-list .doc-item').length >= 1"
                    )
                    resume_selected = await cdp.evaluate(
                        "document.querySelector('.seg-tab[data-mode=\"resume\"]').getAttribute('aria-selected')"
                    )
                    self.assertEqual(resume_selected, "true")

                    # Switch to Knowledge tab (empty doc list)
                    await cdp.evaluate(
                        "document.querySelector('.seg-tab[data-mode=\"knowledge\"]').click()"
                    )
                    await cdp.wait_for(
                        "new URLSearchParams(location.search).get('mode') === 'knowledge' && "
                        "getComputedStyle(document.getElementById('resume-controls')).display === 'none'"
                    )

                    # Switch back to Study tab
                    await cdp.evaluate(
                        "document.querySelector('.seg-tab[data-mode=\"study\"]').click()"
                    )
                    await cdp.wait_for(
                        "new URLSearchParams(location.search).get('mode') === 'study' && "
                        "document.querySelectorAll('#doc-list .doc-item').length >= 1"
                    )

                    # Client-side 1-char and whitespace query validation (must show banner, no lockout, 0 failed reqs)
                    for bad_q in ("   ", "a"):
                        await cdp.evaluate(
                            f"""
                            (() => {{
                              const inp = document.getElementById('query-input');
                              inp.value = {json.dumps(bad_q)};
                              document.getElementById('query-form').requestSubmit();
                            }})()
                            """
                        )
                        await cdp.wait_for(
                            "document.querySelector('#results-area .error-banner') && "
                            "document.querySelector('#results-area .error-banner').textContent.trim().length > 0"
                        )
                        btn_disabled = await cdp.evaluate(
                            "document.getElementById('submit-btn').disabled"
                        )
                        self.assertFalse(btn_disabled, f"[{vp_name}] submitBtn locked after validation error")

                    # Standard flows up to here must have 0 console/page/request errors
                    self.assertEqual(cdp.console_errors, [], f"[{vp_name} workspace-std] console errors")
                    self.assertEqual(cdp.page_errors, [], f"[{vp_name} workspace-std] page errors")
                    self.assertEqual(cdp.failed_requests, [], f"[{vp_name} workspace-std] failed requests")
                    await self._assert_layout_and_computed_styles(cdp, f"{vp_name}:workspace-initial")

                    # Invalid upload error display (non-PDF file -> server returns 400 with errors[])
                    cdp.reset_errors()
                    await cdp.evaluate(
                        """
                        (() => {
                          const input = document.getElementById('file-input');
                          const dt = new DataTransfer();
                          dt.items.add(new File(['not a pdf'], 'bad_notes.txt', { type: 'text/plain' }));
                          input.files = dt.files;
                          input.dispatchEvent(new Event('change', { bubbles: true }));
                        })()
                        """
                    )
                    await cdp.wait_for(
                        "(() => { const el = document.getElementById('upload-status'); "
                        "return el && !/indexing/i.test(el.textContent) && /error|bad_notes|failed|only pdf/i.test(el.textContent); })()"
                    )
                    upload_text = await cdp.evaluate(
                        "document.getElementById('upload-status').textContent"
                    )
                    self.assertNotIn("undefined", upload_text.lower())
                    self.assertEqual(cdp.console_errors, [], f"[{vp_name} invalid-upload] console errors")
                    self.assertEqual(cdp.page_errors, [], f"[{vp_name} invalid-upload] page errors")
                    # Only the intentional /upload 400 is permitted during negative upload test
                    unexpected_failures = [
                        r
                        for r in cdp.failed_requests
                        if not (r.get("status") == 400 and "/upload" in r.get("url", ""))
                    ]
                    self.assertEqual(unexpected_failures, [], f"[{vp_name} invalid-upload] unexpected failed requests")
                    await self._assert_layout_and_computed_styles(cdp, f"{vp_name}:invalid-upload")

                    # (c) Populated Study mode (.answer-card + .citations-grid)
                    cdp.reset_errors()
                    await cdp.evaluate(
                        """
                        (() => {
                          document.getElementById('query-input').value = 'Explain memoization in chapter 3';
                          document.getElementById('query-form').requestSubmit();
                        })()
                        """
                    )
                    await cdp.wait_for(
                        "document.querySelector('#results-area .answer-card') && "
                        "document.querySelectorAll('#results-area .citations-grid .citation-card').length === 2"
                    )
                    self.assertEqual(cdp.console_errors, [], f"[{vp_name} study-results] console errors")
                    self.assertEqual(cdp.page_errors, [], f"[{vp_name} study-results] page errors")
                    self.assertEqual(cdp.failed_requests, [], f"[{vp_name} study-results] failed requests")
                    await self._assert_layout_and_computed_styles(cdp, f"{vp_name}:study-results")

                    # (d) Populated Resume mode (.resume-controls visible + .candidate-grid)
                    cdp.reset_errors()
                    await cdp.evaluate(
                        "document.querySelector('.seg-tab[data-mode=\"resume\"]').click()"
                    )
                    await cdp.wait_for(
                        "getComputedStyle(document.getElementById('resume-controls')).display !== 'none'"
                    )
                    await cdp.evaluate(
                        """
                        (() => {
                          document.getElementById('query-input').value = 'Select top Python and LangGraph engineers';
                          document.getElementById('skills-input').value = 'Python, LangGraph, CI/CD, Git';
                          document.getElementById('top-n-input').value = '2';
                          document.getElementById('query-form').requestSubmit();
                        })()
                        """
                    )
                    await cdp.wait_for(
                        "document.querySelectorAll('#results-area .candidate-grid .candidate-card').length === 2"
                    )
                    self.assertEqual(cdp.console_errors, [], f"[{vp_name} resume-results] console errors")
                    self.assertEqual(cdp.page_errors, [], f"[{vp_name} resume-results] page errors")
                    self.assertEqual(cdp.failed_requests, [], f"[{vp_name} resume-results] failed requests")
                    await self._assert_layout_and_computed_styles(cdp, f"{vp_name}:resume-results")

            finally:
                await cdp.close()

        self._run_async(run_suite())


if __name__ == "__main__":
    unittest.main()
