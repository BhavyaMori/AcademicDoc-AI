"""Central configuration management for AcademicDoc AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_STORAGE_MODE = "local"
VALID_STORAGE_MODES = frozenset({"local", "session"})
DEFAULT_MAX_UPLOAD_SIZE_MB = 20

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5
DEFAULT_MAX_CONTEXT_CHARS = 12000

DEFAULT_MIN_SIMILARITY_THRESHOLD = 0.35
DEFAULT_GROUNDING_SENTENCE_THRESHOLD = 0.45
DEFAULT_LOW_RISK_THRESHOLD = 0.75
DEFAULT_MEDIUM_RISK_THRESHOLD = 0.50


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables and defaults."""

    # API & model settings (API key excluded from repr to avoid accidental leaks)
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    # Project paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    vector_store_dir: Path = PROJECT_ROOT / "data" / "vector_store"
    evaluation_dir: Path = PROJECT_ROOT / "data" / "evaluation"
    faiss_index_filename: str = "academic_docs.index"
    metadata_filename: str = "chunk_metadata.json"

    # Chunking & retrieval parameters
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS

    # Similarity & reliability thresholds (0.0 to 1.0)
    min_similarity_threshold: float = DEFAULT_MIN_SIMILARITY_THRESHOLD
    grounding_sentence_threshold: float = DEFAULT_GROUNDING_SENTENCE_THRESHOLD
    low_risk_threshold: float = DEFAULT_LOW_RISK_THRESHOLD
    medium_risk_threshold: float = DEFAULT_MEDIUM_RISK_THRESHOLD

    # Storage mode: "local" persists under data/; "session" isolates per Streamlit session
    storage_mode: str = DEFAULT_STORAGE_MODE
    max_upload_size_mb: int = DEFAULT_MAX_UPLOAD_SIZE_MB

    @property
    def faiss_index_path(self) -> Path:
        """Return full path to the persisted FAISS index file."""
        return self.vector_store_dir / self.faiss_index_filename

    @property
    def metadata_path(self) -> Path:
        """Return full path to the persisted chunk metadata JSON file."""
        return self.vector_store_dir / self.metadata_filename

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def validate(self, *, require_api_key: bool = True) -> None:
        """Validate configuration values and optionally require GEMINI_API_KEY."""
        errors: list[str] = []

        if require_api_key and not self.has_gemini_api_key:
            errors.append(
                "GEMINI_API_KEY is missing. Copy '.env.example' to '.env' and set "
                "your Gemini API key before running answer generation."
            )

        if not self.gemini_model.strip():
            errors.append("GEMINI_MODEL must not be empty.")

        if not self.embedding_model.strip():
            errors.append("EMBEDDING_MODEL must not be empty.")

        if not self.faiss_index_filename.strip():
            errors.append("faiss_index_filename must not be empty.")

        if not self.metadata_filename.strip():
            errors.append("metadata_filename must not be empty.")

        if self.chunk_size <= 0:
            errors.append("chunk_size must be greater than 0.")

        if self.chunk_overlap < 0:
            errors.append("chunk_overlap must be 0 or greater.")

        if self.chunk_overlap >= self.chunk_size:
            errors.append("chunk_overlap must be strictly smaller than chunk_size.")

        if self.top_k <= 0:
            errors.append("top_k must be greater than 0.")

        if self.max_context_chars <= 0:
            errors.append("max_context_chars must be greater than 0.")

        threshold_fields = {
            "min_similarity_threshold": self.min_similarity_threshold,
            "grounding_sentence_threshold": self.grounding_sentence_threshold,
            "low_risk_threshold": self.low_risk_threshold,
            "medium_risk_threshold": self.medium_risk_threshold,
        }
        for name, value in threshold_fields.items():
            if not (0.0 <= value <= 1.0):
                errors.append(f"{name} must be between 0.0 and 1.0 (got {value}).")

        if self.medium_risk_threshold > self.low_risk_threshold:
            errors.append(
                "medium_risk_threshold must be less than or equal to low_risk_threshold."
            )

        if self.storage_mode not in VALID_STORAGE_MODES:
            errors.append(
                f"storage_mode must be one of {sorted(VALID_STORAGE_MODES)} "
                f"(got '{self.storage_mode}')."
            )

        if self.max_upload_size_mb <= 0:
            errors.append("max_upload_size_mb must be greater than 0.")

        if errors:
            raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))


def detect_default_storage_mode() -> str:
    """Default to session-isolated storage on Streamlit Community Cloud, local otherwise."""
    if os.getenv("STREAMLIT_SHARING_MODE"):
        return "session"
    if Path("/mount/src").exists():
        return "session"
    return DEFAULT_STORAGE_MODE


def _read_streamlit_secret(name: str) -> str | None:
    """Safely read a single key from Streamlit secrets when running inside Streamlit."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None or name not in secrets:
            return None
        value = secrets[name]
        if value is None:
            return None
        text = str(value).strip()
        return text or None
    except Exception:
        return None


def _get_setting(name: str, default: str = "") -> str:
    """Read a setting from OS/dotenv environment first, falling back to Streamlit secrets."""
    env_value = os.getenv(name)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    secret_value = _read_streamlit_secret(name)
    if secret_value is not None:
        return secret_value

    return default


def _parse_int_env(name: str, default: int) -> int:
    raw_value = _get_setting(name, "")
    if not raw_value:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ConfigError(
            f"Environment variable '{name}' must be an integer (got '{raw_value}')."
        ) from exc


def _parse_float_env(name: str, default: float) -> float:
    raw_value = _get_setting(name, "")
    if not raw_value:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ConfigError(
            f"Environment variable '{name}' must be a float (got '{raw_value}')."
        ) from exc


def load_config(
    env_file: Path | str | None = DEFAULT_ENV_PATH,
    *,
    require_api_key: bool = False,
    override_env: bool = False,
) -> AppConfig:
    """Load application configuration from environment variables and optional .env file.

    Args:
        env_file: Path to a .env file to load. Pass None to skip file loading.
        require_api_key: When True, validation fails if GEMINI_API_KEY is missing.
        override_env: When True, values from env_file override existing OS variables.

    Returns:
        Validated AppConfig instance.
    """
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=override_env)

    config = AppConfig(
        gemini_api_key=_get_setting("GEMINI_API_KEY", ""),
        gemini_model=_get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        embedding_model=_get_setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        chunk_size=_parse_int_env("CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
        chunk_overlap=_parse_int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        top_k=_parse_int_env("TOP_K", DEFAULT_TOP_K),
        max_context_chars=_parse_int_env("MAX_CONTEXT_CHARS", DEFAULT_MAX_CONTEXT_CHARS),
        min_similarity_threshold=_parse_float_env(
            "MIN_SIMILARITY_THRESHOLD", DEFAULT_MIN_SIMILARITY_THRESHOLD
        ),
        grounding_sentence_threshold=_parse_float_env(
            "GROUNDING_SENTENCE_THRESHOLD", DEFAULT_GROUNDING_SENTENCE_THRESHOLD
        ),
        low_risk_threshold=_parse_float_env(
            "LOW_RISK_THRESHOLD", DEFAULT_LOW_RISK_THRESHOLD
        ),
        medium_risk_threshold=_parse_float_env(
            "MEDIUM_RISK_THRESHOLD", DEFAULT_MEDIUM_RISK_THRESHOLD
        ),
        storage_mode=_get_setting("STORAGE_MODE", detect_default_storage_mode()).lower(),
        max_upload_size_mb=_parse_int_env("MAX_UPLOAD_SIZE_MB", DEFAULT_MAX_UPLOAD_SIZE_MB),
    )
    config.validate(require_api_key=require_api_key)
    return config
