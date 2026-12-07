# AetherRAG — Multi-Mode Gemini RAG Platform

A custom, futuristic RAG web application built with **FastAPI**, **FAISS**, **SQLite**, and **Google Gemini Free Tier** (`gemini-embedding-001` & `gemini-2.5-flash`).

## Features
1. **Study Studio** — Upload study PDFs and ask questions with page-level citations.
2. **Talent Radar (Resume Assistant)** — Bulk-upload 100–200+ PDF resumes and rank the Top N candidates using a 2-stage hybrid retriever (FAISS semantic search + exact skill matching + Gemini structured ranking).
3. **Knowledge Vault** — Upload domain/field documentation and get strictly grounded answers with source attribution.
4. **Free-Tier Quota Shield** — Global sliding-window rate limiter (**5 agent queries per 10 minutes**) persisted in SQLite with a live countdown HUD.

## Local Setup
1. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies (already installed if setup completed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure your Gemini API key:
   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_actual_key
   ```
4. Run the server:
   ```powershell
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open `http://localhost:8000` for the Landing Page and `http://localhost:8000/app` for the Workspace.

## Hostinger Deployment (VPS / Cloud / Docker)
1. Upload the project to your Hostinger server and create `.env` with `GEMINI_API_KEY`.
2. Create and activate the Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run with Uvicorn behind Nginx (or systemd):
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
   *(Keep `--workers 1` so the in-process FAISS index stays synchronized with SQLite.)*
