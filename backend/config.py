"""Central configuration and secure logging setup for DocuPilot."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key",
    "your_gemini_api_key_here",
    "paste_your_key_here",
    "changeme",
    "none",
    "null",
}


class SecretRedactingFilter(logging.Filter):
    """Prevents sensitive API keys from ever appearing in log output."""

    def __init__(self, secret_getter) -> None:
        super().__init__()
        self._secret_getter = secret_getter

    def filter(self, record: logging.LogRecord) -> bool:
        secret = self._secret_getter()
        if secret and len(secret) >= 8:
            if isinstance(record.msg, str) and secret in record.msg:
                record.msg = record.msg.replace(secret, "***REDACTED***")
            if record.args:
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        arg.replace(secret, "***REDACTED***") if isinstance(arg, str) else arg
                        for arg in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        k: v.replace(secret, "***REDACTED***") if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
        return True


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuPilot – AI Business Document Intelligence Assistant"
    app_version: str = "1.0.0"

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.6-flash")
    gemini_fallback_models: str = Field(
        default="gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-2.5-flash"
    )
    gemini_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chroma_collection_name: str = Field(default="docupilot_chunks")

    chunk_size: int = Field(default=1000, ge=200, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    top_k_results: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.0, ge=0.0, le=0.95)
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)

    backend_host: str = Field(default="127.0.0.1")
    backend_port: int = Field(default=8000)
    backend_url: str = Field(default="http://127.0.0.1:8000")
    log_level: str = Field(default="INFO")

    uploads_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    samples_dir: Path = Field(default=PROJECT_ROOT / "data" / "samples")
    chroma_dir: Path = Field(default=PROJECT_ROOT / "database" / "chroma_db")
    logs_dir: Path = Field(default=PROJECT_ROOT / "logs")

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def metadata_file_path(self) -> Path:
        return self.uploads_dir / "documents_metadata.json"

    @property
    def activity_file_path(self) -> Path:
        return self.uploads_dir / "activity_log.json"

    @property
    def fallback_models_list(self) -> List[str]:
        return [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]

    def is_gemini_configured(self) -> bool:
        cleaned = (self.gemini_api_key or "").strip()
        return cleaned.lower() not in _PLACEHOLDER_KEYS and len(cleaned) >= 10

    def masked_api_key(self) -> str:
        """Return binary configuration status only without exposing any key characters."""
        return "Configured" if self.is_gemini_configured() else "Not Configured"

    def ensure_directories(self) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


_settings_instance: Settings | None = None
_logging_configured = False


def get_settings() -> Settings:
    """Return the cached Settings instance, creating directories as needed."""
    global _settings_instance
    if _settings_instance is None:
        if ENV_FILE_PATH.exists():
            load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)
        _settings_instance = Settings()
        _settings_instance.ensure_directories()
    return _settings_instance


def reload_settings() -> Settings:
    """Reload settings from `.env` (useful after adding GEMINI_API_KEY without restart)."""
    global _settings_instance
    if ENV_FILE_PATH.exists():
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    new_settings = Settings()
    new_settings.ensure_directories()
    _settings_instance = new_settings
    return new_settings


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Set up rotating file + console logging with API-key redaction."""
    global _logging_configured
    active_settings = settings or get_settings()
    active_settings.ensure_directories()

    root_logger = logging.getLogger("docupilot")
    level_name = (active_settings.log_level or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root_logger.setLevel(level)

    if not _logging_configured:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        redactor = SecretRedactingFilter(lambda: get_settings().gemini_api_key)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.addFilter(redactor)

        log_path = active_settings.logs_dir / "docupilot.log"
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)

        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)
        root_logger.propagate = False
        _logging_configured = True

    return root_logger


def get_env_setup_instructions() -> str:
    """Clear user instructions for setting GEMINI_API_KEY."""
    env_display = os.path.normpath(str(ENV_FILE_PATH))
    return (
        "Google Gemini API key is not configured. "
        f"Create or edit '{env_display}', add a line 'GEMINI_API_KEY=your_actual_key_here', "
        "save the file, and click 'Reload Configuration' in Settings (or restart the backend)."
    )
