"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for the RAG platform."""

    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    chat_model: str = "gemini-3.5-flash"

    # Global rate limit: 5 questions per 10 minutes (600 seconds)
    rate_limit_max_requests: int = 5
    rate_limit_window_seconds: int = 600

    # Chunking parameters
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Storage paths
    data_dir: Path = BASE_DIR / "data"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    db_path: Path = BASE_DIR / "data" / "rag_vault.db"
    faiss_dir: Path = BASE_DIR / "data" / "faiss"

    host: str = "0.0.0.0"
    port: int = 8000

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Ensure storage directories exist at startup
for directory in (settings.data_dir, settings.upload_dir, settings.faiss_dir):
    directory.mkdir(parents=True, exist_ok=True)
