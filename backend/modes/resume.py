"""Talent Radar (Resume Assistant): LangChain 2-stage hybrid ranking for 100-200+ resumes."""

import json
import math
import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from backend.database import get_all_documents_with_text
from backend.rag_engine import SQLiteVectorRetriever, extract_llm_text, get_llm

RESUME_SYSTEM_PROMPT = """You are an expert Technical Recruiter and Talent Analyst.
You will receive a hiring query, required/desired skills, and the top shortlisted candidate resumes.
Select and rank the exact requested number of TOP candidates based strictly on their resume text.

Return ONLY a valid JSON object (no markdown fences) with this exact structure:
{{
  "candidates": [
    {{
      "filename": "exact_filename.pdf",
      "match_score": 92,
      "matched_skills": ["Python", "LangGraph"],
      "missing_skills": ["CI/CD"],
      "summary": "2-sentence explanation of why this candidate fits.",
      "evidence": "Short direct quote or concrete project highlight from the resume."
    }}
  ]
}}
Order candidates from highest match_score to lowest. Do not invent skills not present in the resume."""

RESUME_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RESUME_SYSTEM_PROMPT),
        (
            "human",
            "HIRING QUERY: {query}\n"
            "TARGET SKILLS: {skills}\n"
            "REQUESTED TOP COUNT: {top_n}\n\n"
            "SHORTLISTED RESUMES:\n{shortlist}",
        ),
    ]
)


def _extract_query_terms(query: str, skills: list[str]) -> list[str]:
    """Build normalized skill/keyword list from explicit skills or query tokens."""
    seen: set[str] = set()
    terms: list[str] = []

    if skills:
        for raw in skills:
            cleaned = raw.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                terms.append(cleaned)
        return terms

    stop_words = {
        "select", "me", "the", "top", "four", "best", "resumes", "resume", "which",
        "have", "these", "five", "technologies", "like", "and", "or", "with", "for",
        "find", "candidates", "who", "know", "skills", "in", "of", "a", "an", "to",
    }
    tokens = re.findall(r"[A-Za-z0-9+#./-]+", query)
    for token in tokens:
        cleaned = token.lstrip("-/").rstrip("./-")
        if len(cleaned) > 1 and cleaned.lower() not in stop_words and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            terms.append(cleaned)
    return terms


def _skill_matches(skill: str, text_lower: str) -> bool:
    """Boundary-aware case-insensitive skill match preventing substring false positives."""
    needle = skill.strip().lower()
    if not needle:
        return False
    escaped = re.escape(needle)
    trailing_boundary = r"(?!\w)" if needle[-1] in "+#" else r"(?!(?:\w|[+#&/]))"
    pattern = rf"(?<![\w&/]){escaped}{trailing_boundary}"
    return re.search(pattern, text_lower) is not None


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw LLM output with optional fences or surrounding prose."""
    text = raw_text.strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced_matches = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in fenced_matches:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _normalize_candidates(raw_candidates: Any, top_n: int) -> list[dict[str, Any]]:
    """Validate and normalize parsed candidate objects from LLM output."""
    if not isinstance(raw_candidates, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or "").strip()
        if not filename:
            continue

        raw_score = item.get("match_score", 0)
        score = 0
        if not isinstance(raw_score, bool):
            try:
                num = float(raw_score)
                if math.isfinite(num):
                    score = max(0, min(100, int(round(num))))
            except (TypeError, ValueError):
                score = 0

        raw_matched = item.get("matched_skills")
        matched_skills = (
            [str(s).strip() for s in raw_matched if str(s).strip()]
            if isinstance(raw_matched, list)
            else []
        )

        raw_missing = item.get("missing_skills")
        missing_skills = (
            [str(s).strip() for s in raw_missing if str(s).strip()]
            if isinstance(raw_missing, list)
            else []
        )

        normalized.append(
            {
                "filename": filename,
                "match_score": score,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "summary": str(item.get("summary") or "").strip(),
                "evidence": str(item.get("evidence") or "").strip(),
            }
        )
        if len(normalized) >= top_n:
            break

    return normalized


def rank_resumes(
    query: str,
    skills: list[str] | None = None,
    top_n: int = 4,
) -> dict[str, Any]:
    """Two-stage hybrid ranking across all uploaded resumes using LangChain."""
    all_docs = get_all_documents_with_text("resume")
    total_scanned = len(all_docs)
    if total_scanned == 0:
        return {
            "candidates": [],
            "total_resumes_scanned": 0,
            "shortlisted_count": 0,
            "message": "No resumes uploaded yet. Upload resumes to begin ranking.",
        }

    target_skills = _extract_query_terms(query, skills or [])

    # Stage 1A: LangChain SQLiteVectorRetriever semantic retrieval
    retriever = SQLiteVectorRetriever(mode="resume", top_k=min(80, total_scanned * 3))
    semantic_hits = retriever.invoke(query)
    semantic_by_doc: dict[str, float] = {}
    for hit in semantic_hits:
        doc_id = hit.metadata["doc_id"]
        semantic_by_doc[doc_id] = max(
            semantic_by_doc.get(doc_id, 0.0), float(hit.metadata["score"])
        )

    # Stage 1B: Boundary-aware keyword skill matching + combined local score
    scored_docs: list[tuple[float, dict[str, Any], list[str]]] = []
    for doc in all_docs:
        text_lower = doc["full_text"].lower()
        matched = [
            skill for skill in target_skills
            if _skill_matches(skill, text_lower)
        ]
        skill_ratio = (len(matched) / len(target_skills)) if target_skills else 0.0
        sem_score = max(0.0, semantic_by_doc.get(doc["id"], 0.0))
        combined = (0.60 * skill_ratio) + (0.40 * sem_score)
        scored_docs.append((combined, doc, matched))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    shortlist_size = min(total_scanned, max(top_n * 2, 8))
    shortlist = scored_docs[:shortlist_size]

    # Stage 2: LangChain LCEL chain evaluates only the top shortlisted resumes
    candidate_blocks: list[str] = []
    for _, doc, matched in shortlist:
        snippet = doc["full_text"][:4000]
        candidate_blocks.append(
            f"=== RESUME: {doc['filename']} (Local Keyword Hits: {', '.join(matched) or 'None'}) ===\n{snippet}"
        )

    chain = RESUME_PROMPT | get_llm(temperature=0.1) | RunnableLambda(extract_llm_text)
    raw_json = chain.invoke(
        {
            "query": query,
            "skills": ", ".join(target_skills) if target_skills else "Infer from query",
            "top_n": min(top_n, total_scanned),
            "shortlist": "\n\n".join(candidate_blocks),
        }
    )

    parsed = _extract_json_object(raw_json)
    candidates = _normalize_candidates(
        parsed.get("candidates") if parsed else None,
        top_n=top_n,
    )

    if not candidates:
        candidates = [
            {
                "filename": doc["filename"],
                "match_score": max(0, min(100, int(round(score * 100)))),
                "matched_skills": matched,
                "missing_skills": [s for s in target_skills if s not in matched],
                "summary": "Ranked via hybrid semantic and keyword matching.",
                "evidence": (
                    doc["full_text"][:220] + "..."
                    if len(doc["full_text"]) > 220
                    else doc["full_text"]
                ),
            }
            for score, doc, matched in shortlist[:top_n]
        ]

    return {
        "candidates": candidates,
        "total_resumes_scanned": total_scanned,
        "shortlisted_count": len(shortlist),
    }
