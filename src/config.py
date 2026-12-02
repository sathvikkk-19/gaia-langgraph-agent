"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the LangGraph agent and evaluation harness."""

    google_api_key: str = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_fallback_model: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")
    hf_embedding_model: str = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    app_host: str = os.getenv("APP_HOST", "127.0.0.1")
    app_port: int = int(os.getenv("APP_PORT", "7860"))
    custom_domain: str = os.getenv("CUSTOM_DOMAIN", "").strip()
    data_dir: Path = PROJECT_ROOT / "data"
    checkpoint_db: Path = PROJECT_ROOT / "data" / "agent_checkpoints.sqlite"
    faiss_dir: Path = PROJECT_ROOT / "data" / "faiss_index"
    downloads_dir: Path = PROJECT_ROOT / "data" / "downloads"
    gaia_api_url: str = "https://agents-course-unit4-scoring.hf.space"
    max_agent_steps: int = 12

    def ensure_dirs(self) -> None:
        """Create local runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
