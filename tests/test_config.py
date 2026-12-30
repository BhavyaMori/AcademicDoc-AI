"""Unit tests for src.config."""

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    AppConfig,
    ConfigError,
    load_config,
)


def test_load_config_defaults_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    config = load_config(env_file=None, require_api_key=False)

    assert config.gemini_model == DEFAULT_GEMINI_MODEL
    assert config.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert config.has_gemini_api_key is False
    assert config.faiss_index_path == config.vector_store_dir / config.faiss_index_filename
    assert config.metadata_path == config.vector_store_dir / config.metadata_filename


def test_load_config_requires_api_key_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="GEMINI_API_KEY is missing"):
        load_config(env_file=None, require_api_key=True)


def test_load_config_from_env_file_does_not_leak_key_in_repr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    secret_value = "fake-test-secret-12345"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GEMINI_API_KEY={secret_value}\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n"
        "CHUNK_SIZE=1000\n"
        "CHUNK_OVERLAP=200\n"
        "TOP_K=4\n"
        "MIN_SIMILARITY_THRESHOLD=0.4\n",
        encoding="utf-8",
    )

    config = load_config(env_file=env_file, require_api_key=True, override_env=True)

    assert config.has_gemini_api_key is True
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 200
    assert config.top_k == 4
    assert config.min_similarity_threshold == 0.4
    assert secret_value not in repr(config)


def test_validate_rejects_invalid_chunk_overlap() -> None:
    config = AppConfig(chunk_size=500, chunk_overlap=500)

    with pytest.raises(ConfigError, match="chunk_overlap"):
        config.validate(require_api_key=False)


def test_validate_rejects_out_of_range_threshold() -> None:
    config = AppConfig(min_similarity_threshold=1.5)

    with pytest.raises(ConfigError, match="min_similarity_threshold"):
        config.validate(require_api_key=False)


def test_validate_rejects_inverted_risk_thresholds() -> None:
    config = AppConfig(low_risk_threshold=0.4, medium_risk_threshold=0.6)

    with pytest.raises(ConfigError, match="medium_risk_threshold"):
        config.validate(require_api_key=False)


def test_invalid_numeric_env_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOP_K", "not-a-number")

    with pytest.raises(ConfigError, match="TOP_K"):
        load_config(env_file=None, require_api_key=False)


def test_storage_mode_validation_and_streamlit_cloud_autodetect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STORAGE_MODE", raising=False)
    monkeypatch.setenv("STREAMLIT_SHARING_MODE", "true")
    cloud_cfg = load_config(env_file=None, require_api_key=False)
    assert cloud_cfg.storage_mode == "session"

    monkeypatch.setenv("STORAGE_MODE", "local")
    override_cfg = load_config(env_file=None, require_api_key=False)
    assert override_cfg.storage_mode == "local"

    with pytest.raises(ConfigError, match="storage_mode"):
        AppConfig(storage_mode="invalid_mode").validate(require_api_key=False)


def test_load_config_reads_streamlit_secrets_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "GEMINI_API_KEY": "fake-secret-from-st-secrets",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
        },
    )

    cfg = load_config(env_file=None, require_api_key=True)
    assert cfg.has_gemini_api_key is True
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert "fake-secret-from-st-secrets" not in repr(cfg)
