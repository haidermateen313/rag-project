"""FastAPI entry point serving the RAG API and custom futuristic frontend."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from backend.config import BASE_DIR
from backend.database import (
    clear_mode_documents,
    delete_document,
    init_db,
    list_documents,
)
from backend.modes.knowledge import ask_knowledge
from backend.modes.resume import rank_resumes
from backend.modes.study import ask_study
from backend.rag_engine import VALID_MODES, ingest_pdf, reset_mode_index
from backend.rate_limiter import RateLimitStatus, consume_quota, get_quota_status

FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AetherRAG — Multi-Mode Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


class ResumeRankRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    skills: list[str] = Field(default_factory=list)
    top_n: int = Field(default=4, ge=1, le=20)

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("skills", mode="before")
    @classmethod
    def _normalize_skills(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            return [s.strip() for s in value if isinstance(s, str) and s.strip()]
        return value


def _quota_dict(status: RateLimitStatus) -> dict[str, Any]:
    return {
        "allowed": status.allowed,
        "limit": status.limit,
        "used": status.used,
        "remaining": status.remaining,
        "reset_in_seconds": status.reset_in_seconds,
    }


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, mode: str) -> RateLimitStatus:
    status = consume_quota(client_id=_client_ip(request), mode=mode)
    if not status.allowed:
        raise HTTPException(
            status_code=429,
            detail={
                "message": (
                    f"Free-tier rate limit reached ({status.limit} questions per 10 minutes). "
                    f"Please wait {status.reset_in_seconds}s."
                ),
                "quota": _quota_dict(status),
            },
        )
    return status


# --- Page Routes --------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def serve_landing():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/app", include_in_schema=False)
async def serve_app():
    return FileResponse(str(FRONTEND_DIR / "app.html"))


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="7" fill="#1d1d1f"/>'
        '<text x="16" y="22" text-anchor="middle" font-family="sans-serif" '
        'font-size="18" font-weight="700" fill="#ffffff">A</text></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


# --- System & Quota Routes ----------------------------------------------------

@app.get("/api/health")
async def health_check():
    return {"status": "ok"}


@app.get("/api/quota")
async def read_quota():
    return {"quota": _quota_dict(get_quota_status())}


# --- Document Management Routes ----------------------------------------------

@app.get("/api/documents/{mode}")
async def get_documents(mode: str):
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")
    return {"documents": list_documents(mode)}


@app.post("/api/documents/{mode}/upload")
async def upload_documents(mode: str, files: list[UploadFile] = File(...)):
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    uploaded: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for file in files:
        filename = Path(file.filename or "document.pdf").name
        try:
            if not filename.lower().endswith(".pdf"):
                errors.append({"filename": filename, "error": "Only PDF files are supported."})
                continue
            content = await file.read()
            result = ingest_pdf(mode=mode, filename=filename, file_bytes=content)
            uploaded.append(result)
        except Exception as exc:
            errors.append({"filename": filename, "error": str(exc)})
        finally:
            await file.close()

    status_code = 200 if uploaded or not errors else 400
    return JSONResponse(
        status_code=status_code,
        content={
            "uploaded": uploaded,
            "errors": errors,
            "total_uploaded": len(uploaded),
        },
    )


@app.delete("/api/documents/{mode}/{doc_id}")
async def remove_document(mode: str, doc_id: str):
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")
    deleted = delete_document(doc_id, mode=mode)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": doc_id}


@app.delete("/api/documents/{mode}")
async def clear_documents(mode: str):
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")
    count = clear_mode_documents(mode)
    reset_mode_index(mode)
    return {"cleared": count}


# --- 3 RAG Mode Query Routes --------------------------------------------------

@app.post("/api/study/ask")
async def study_ask(payload: QuestionRequest, request: Request):
    quota = _enforce_rate_limit(request, mode="study")
    try:
        result = ask_study(payload.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**result, "quota": _quota_dict(quota)}


@app.post("/api/knowledge/ask")
async def knowledge_ask(payload: QuestionRequest, request: Request):
    quota = _enforce_rate_limit(request, mode="knowledge")
    try:
        result = ask_knowledge(payload.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**result, "quota": _quota_dict(quota)}


@app.post("/api/resumes/rank")
async def resumes_rank(payload: ResumeRankRequest, request: Request):
    quota = _enforce_rate_limit(request, mode="resume")
    try:
        result = rank_resumes(
            query=payload.query,
            skills=payload.skills,
            top_n=payload.top_n,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**result, "quota": _quota_dict(quota)}
