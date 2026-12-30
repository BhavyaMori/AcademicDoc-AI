"""Question-answering chat view and source citation display."""

from __future__ import annotations

import streamlit as st

from src.pipeline import AcademicDocPipeline, QueryResult


def _render_sources(result: QueryResult) -> None:
    """Render exact retrieved source passages with document and page metadata."""
    scored_chunks = result.retrieval.scored_chunks
    if not scored_chunks:
        return

    cited_ids = set(result.answer.cited_chunk_ids)
    label = f"Sources ({len(scored_chunks)} retrieved passage(s))"

    with st.expander(label, expanded=not result.answer.is_abstained):
        for idx, (chunk, score) in enumerate(scored_chunks, start=1):
            is_cited = chunk.chunk_id in cited_ids
            badge = "Cited" if is_cited else "Retrieved"
            st.markdown(
                f"**[SOURCE {idx}] · {badge}**  \n"
                f"**Document:** {chunk.doc_name}  \n"
                f"**Page:** {chunk.page_number}  \n"
                f"**Similarity:** `{score:.3f}` | **Chunk ID:** `{chunk.chunk_id}`"
            )
            if chunk.section_hint:
                st.caption(f"Section: {chunk.section_hint}")
            st.text(chunk.text)
            if idx < len(scored_chunks):
                st.divider()


def _render_result_card(result: QueryResult) -> None:
    """Render a single question, answer or abstention notice, and its sources."""
    st.markdown(f"**Question:** {result.query}")

    if result.answer.is_abstained:
        reason = result.answer.abstention_reason or "Insufficient supporting evidence."
        st.warning(f"**Abstained:** {result.answer.answer}\n\n*Reason:* {reason}")
        if result.answer.error:
            st.error(result.answer.error)
    else:
        st.markdown("**Answer**")
        st.write(result.answer.answer)
        if result.answer.error:
            st.caption(f"Note: {result.answer.error}")

    _render_sources(result)


def render_chat_view(pipeline: AcademicDocPipeline) -> None:
    """Render the academic document Q&A interface."""
    st.subheader("Ask Academic Documents")
    st.caption(
        "Ask specific questions about attendance policies, examination rules, "
        "grading, deadlines, or student handbook regulations."
    )

    if not pipeline.has_documents:
        st.info(
            "Upload and index at least one academic PDF in the sidebar before asking questions."
        )

    with st.form(key="qa_form", clear_on_submit=True):
        question = st.text_input(
            "Enter your question",
            placeholder="e.g., What is the minimum attendance requirement for final examinations?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Ask Question", type="primary")

    if submitted:
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            st.warning("Please enter a question before submitting.")
        else:
            with st.spinner("Searching documents and evaluating answer reliability..."):
                try:
                    result = pipeline.ask_question(cleaned_question)
                except ValueError as exc:
                    st.warning(str(exc))
                except Exception:
                    st.error(
                        "An unexpected error occurred while processing your question. "
                        "Please try again."
                    )
                else:
                    history: list[QueryResult] = st.session_state.setdefault("chat_history", [])
                    history.append(result)
                    st.session_state["latest_result"] = result

    history: list[QueryResult] = st.session_state.get("chat_history", [])
    if not history:
        return

    st.divider()
    for idx, item in enumerate(reversed(history)):
        _render_result_card(item)
        if idx < len(history) - 1:
            st.divider()
