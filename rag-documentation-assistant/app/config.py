"""Application configuration loaded from environment variables and .env files."""

from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

# Support both standard .env and Windows-created .env.txt seamlessly
for _env_candidate in (BASE_DIR / ".env", BASE_DIR / ".env.txt"):
    if _env_candidate.exists():
        load_dotenv(dotenv_path=_env_candidate, override=False)


class Settings(BaseSettings):
    """Runtime settings for LLM, embeddings, vector store, and RAG workflow."""

    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chroma_persist_dir: str = str(BASE_DIR / "chroma_db")
    chroma_collection_name: str = "tech_docs"
    corpus_dir: str = str(BASE_DIR / "data" / "corpus")
    doc_registry_path: str = str(BASE_DIR / "data" / "doc_registry.json")
    feedback_path: str = str(BASE_DIR / "data" / "feedback.jsonl")

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    max_retries: int = 2
    max_hallucination_retries: int = 1
    enable_hallucination_check: bool = True
    auto_ingest_on_startup: bool = True

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.txt"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("google_api_key", "gemini_model", "embedding_model", mode="before")
    @classmethod
    def strip_strings(cls, value: str) -> str:
        """Strip accidental whitespace from .env values."""
        return value.strip() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
