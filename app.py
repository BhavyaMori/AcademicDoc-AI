"""Streamlit entry point for AcademicDoc AI."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from src.config import ConfigError, load_config
from src.embedding_generator import EmbeddingGenerator
from src.pipeline import AcademicDocPipeline
from src.ui.chat_view import render_chat_view
from src.ui.evaluation_view import render_benchmark_section, render_evaluation_view
from src.ui.sidebar import render_sidebar

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .academic-header {
        border-bottom: 1px solid #d0d7de;
        padding-bottom: 0.75rem;
        margin-bottom: 1.5rem;
    }
    .academic-header h1 {
        color: #1f3a5f;
        margin-bottom: 0.15rem;
        font-size: 2rem;
    }
    .academic-subtitle {
        color: #3d5166;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 0.25rem;
    }
    .academic-desc {
        color: #57606a;
        font-size: 0.92rem;
        margin-bottom: 0;
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def _get_shared_embedding_generator(model_name: str) -> EmbeddingGenerator:
    """Share only the stateless read-only embedding model across sessions to save RAM."""
    return EmbeddingGenerator(model_name=model_name)


def _init_session_state() -> AcademicDocPipeline:
    """Initialize session state keys once per session without storing API secrets.

    In ``session`` storage mode (used automatically on Streamlit Community Cloud),
    each browser session receives an isolated temporary directory so uploaded PDFs
    and FAISS vectors never leak across concurrent users.
    """
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "last_index_summary" not in st.session_state:
        st.session_state["last_index_summary"] = None
    if "last_benchmark_artifact" not in st.session_state:
        st.session_state["last_benchmark_artifact"] = None
    if "last_benchmark_path" not in st.session_state:
        st.session_state["last_benchmark_path"] = None
    if "pipeline" not in st.session_state:
        base_config = load_config(require_api_key=False)
        shared_embedder = _get_shared_embedding_generator(base_config.embedding_model)

        if base_config.storage_mode == "session":
            session_root = Path(tempfile.mkdtemp(prefix="academicdoc_session_"))
            st.session_state["session_temp_dir"] = str(session_root)
            session_config = replace(
                base_config,
                uploads_dir=session_root / "uploads",
                vector_store_dir=session_root / "vector_store",
            )
            st.session_state["pipeline"] = AcademicDocPipeline(
                config=session_config,
                embedding_generator=shared_embedder,
                auto_load=False,
            )
        else:
            st.session_state["pipeline"] = AcademicDocPipeline(
                config=base_config,
                embedding_generator=shared_embedder,
                auto_load=True,
            )
    return st.session_state["pipeline"]


def _render_header() -> None:
    """Render the clean academic application header."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="academic-header">
            <h1>AcademicDoc AI</h1>
            <p class="academic-subtitle">Reliable Question Answering from Academic Documents</p>
            <p class="academic-desc">
                Upload academic documents, ask questions, and receive evidence-based answers
                with source citations and reliability evaluation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure and render the AcademicDoc AI Streamlit application."""
    st.set_page_config(
        page_title="AcademicDoc AI",
        page_icon="🎓",
        layout="wide",
    )
    _render_header()

    try:
        pipeline = _init_session_state()
    except ConfigError as exc:
        st.error(f"Application configuration error: {exc}")
        return
    except Exception:
        logger.exception("Failed to initialize AcademicDoc AI pipeline.")
        st.error(
            "AcademicDoc AI failed to initialize. Please verify your installation and try again."
        )
        return

    render_sidebar(pipeline)

    chat_col, eval_col = st.columns([1.55, 1.0], gap="large")
    with chat_col:
        render_chat_view(pipeline)
    with eval_col:
        render_evaluation_view(st.session_state.get("latest_result"))

    render_benchmark_section(pipeline)


if __name__ == "__main__":
    main()
