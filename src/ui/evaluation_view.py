"""Reliability evaluation panel for the latest QA response."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.benchmark import (
    DEFAULT_BENCHMARK_PATH,
    BenchmarkDataError,
    BenchmarkRunArtifact,
    BenchmarkRunner,
    load_benchmark_dataset,
    load_benchmark_metadata,
    save_benchmark_results,
)
from src.pipeline import AcademicDocPipeline, QueryResult

HEURISTIC_DISCLAIMER = (
    "Reliability metrics are heuristic indicators based on retrieval similarity, "
    "sentence support similarity, citations, and numeric consistency. They do not "
    "prove factual correctness or guarantee that every generated claim is fully supported."
)

_RISK_STYLES = {
    "Low": ("#1b5e20", "#e8f5e9"),
    "Medium": ("#8a5a00", "#fff8e1"),
    "High": ("#8e1b1b", "#ffebee"),
}


def _render_risk_badge(risk_level: str) -> None:
    """Display a restrained, high-contrast academic risk badge."""
    fg, bg = _RISK_STYLES.get(risk_level, ("#37474f", "#eceff1"))
    st.markdown(
        f'<div style="background:{bg};color:{fg};border:1px solid {fg}33;'
        'border-radius:6px;padding:10px 14px;font-weight:600;margin-bottom:12px;">'
        f"Overall Risk Level: {risk_level}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_evaluation_view(latest_result: QueryResult | None) -> None:
    """Render reliability evaluation metrics and flags for the latest response."""
    st.subheader("Reliability Evaluation")
    st.caption(HEURISTIC_DISCLAIMER)

    if latest_result is None:
        st.info("Submit a question to view reliability and groundedness evaluation.")
        return

    report = latest_result.evaluation
    answer = latest_result.answer
    retrieval = latest_result.retrieval

    _render_risk_badge(report.risk_level)

    if answer.is_abstained or report.is_abstained:
        st.warning(
            "**Answer Not Generated (Abstained)**  \n"
            f"{answer.abstention_reason or 'Insufficient evidence or generation error.'}"
        )
        context_status = (
            "Candidate passages passed retrieval threshold."
            if retrieval.has_sufficient_context
            else "No passages met the retrieval similarity threshold."
        )
        st.caption(
            f"Retrieval status: {context_status} "
            f"(Top similarity: `{retrieval.top_score:.3f}` | "
            f"Threshold: `{retrieval.threshold_used:.3f}`)"
        )
        if answer.error:
            st.error(answer.error)
        if report.flags:
            with st.expander("Evaluation Flags", expanded=True):
                for flag in report.flags:
                    st.write(f"- {flag}")
        return

    row1_a, row1_b = st.columns(2)
    row1_a.metric("Retrieval Confidence", f"{report.retrieval_confidence:.2f}")
    row1_b.metric("Mean Retrieval Score", f"{report.mean_retrieval_score:.2f}")

    row2_a, row2_b = st.columns(2)
    row2_a.metric("Groundedness Score", f"{report.groundedness_score:.2f}")
    row2_b.metric("Unsupported Claim Rate", f"{report.unsupported_claim_rate:.0%}")

    row3_a, row3_b = st.columns(2)
    row3_a.metric("Citation Validity Rate", f"{report.citation_validity_rate:.0%}")
    row3_b.metric("Numeric Consistency", f"{report.numeric_consistency_rate:.0%}")

    if report.invalid_citations:
        st.error(f"Invalid citations: {', '.join(report.invalid_citations)}")

    if report.unverified_numbers:
        st.warning(f"Unverified numbers: {', '.join(report.unverified_numbers)}")

    if report.flags:
        with st.expander(f"Evaluation Flags ({len(report.flags)})", expanded=True):
            for flag in report.flags:
                st.write(f"- {flag}")

    if report.sentence_evaluations:
        with st.expander(
            f"Sentence-Level Support ({len(report.sentence_evaluations)})",
            expanded=False,
        ):
            for sent_eval in report.sentence_evaluations:
                status = "Supported" if sent_eval.is_supported else "Needs Review"
                st.markdown(
                    f"**{status}** (`{sent_eval.max_similarity:.2f}`) — {sent_eval.sentence}"
                )
                if sent_eval.best_doc_name and sent_eval.best_page_number is not None:
                    st.caption(
                        f"Closest passage: {sent_eval.best_doc_name}, "
                        f"Page {sent_eval.best_page_number} (`{sent_eval.best_chunk_id}`)"
                    )
                if sent_eval.has_unverified_numbers:
                    st.caption(
                        f"Unverified numbers: {', '.join(sent_eval.unverified_numbers)}"
                    )
                st.divider()


def _format_optional_pct(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "N/A"


def render_benchmark_section(pipeline: AcademicDocPipeline) -> None:
    """Render the on-demand benchmark evaluation section without affecting chat."""
    st.divider()
    st.subheader("Benchmark Evaluation")
    st.caption(
        "Evaluates retrieval hit rate, abstention accuracy, false abstention rate, "
        "groundedness, citation validity, unsupported claim rate, and numeric consistency "
        "across a structured set of answerable and unanswerable academic questions."
    )

    dataset_path = pipeline.config.evaluation_dir / DEFAULT_BENCHMARK_PATH.name
    try:
        questions = load_benchmark_dataset(dataset_path)
    except BenchmarkDataError as exc:
        st.error(f"Benchmark dataset could not be loaded: {exc}")
        return

    meta = load_benchmark_metadata(dataset_path)
    answerable_count = sum(1 for q in questions if q.answerable)
    unanswerable_count = len(questions) - answerable_count

    info_a, info_b, info_c = st.columns(3)
    info_a.metric("Benchmark Questions", len(questions))
    info_b.metric("Answerable", answerable_count)
    info_c.metric("Unanswerable", unanswerable_count)

    if meta.get("is_template"):
        st.info(
            "Template dataset: placeholder document names, page numbers, and expected "
            "answers are included as an example structure only. Results from this "
            "template do not represent real-world accuracy until replaced with verified "
            "entries from your own academic PDFs."
        )

    can_run = pipeline.has_documents and len(questions) > 0 and not pipeline.is_index_corrupted
    if not pipeline.has_documents:
        st.caption("Upload and index academic PDFs in the sidebar before running the benchmark.")

    if st.button("Run Benchmark", disabled=not can_run, key="run_benchmark_button"):
        progress_bar = st.progress(0.0, text="Starting benchmark evaluation...")

        def _on_progress(current: int, total: int, message: str) -> None:
            progress_bar.progress(min(max(current / max(total, 1), 0.0), 1.0), text=message)

        try:
            runner = BenchmarkRunner(pipeline, evaluation_dir=pipeline.config.evaluation_dir)
            artifact = runner.run_benchmark(
                questions,
                dataset_name=str(meta.get("dataset_name", dataset_path.name)),
                progress_callback=_on_progress,
            )
            saved_path = save_benchmark_results(
                artifact,
                evaluation_dir=pipeline.config.evaluation_dir,
            )
        except Exception:
            progress_bar.empty()
            st.error("Benchmark execution failed unexpectedly. Please check your configuration.")
            return

        progress_bar.empty()
        st.session_state["last_benchmark_artifact"] = artifact
        st.session_state["last_benchmark_path"] = str(saved_path)

    artifact = st.session_state.get("last_benchmark_artifact")
    saved_path_str = st.session_state.get("last_benchmark_path")
    if not isinstance(artifact, BenchmarkRunArtifact):
        return

    res = artifact.result
    if saved_path_str:
        st.success(f"Benchmark completed. Results saved as `{Path(saved_path_str).name}`.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Retrieval Hit Rate", _format_optional_pct(res.retrieval_hit_rate))
    m2.metric("Abstention Accuracy", _format_optional_pct(res.abstention_accuracy))
    m3.metric("False Abstention Rate", _format_optional_pct(res.false_abstention_rate))
    m4.metric("Mean Groundedness", f"{res.mean_groundedness:.2f}")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Citation Validity", f"{res.mean_citation_validity:.0%}")
    m6.metric("Unsupported Claim Rate", f"{res.mean_unsupported_claim_rate:.0%}")
    m7.metric("Numeric Consistency", f"{res.mean_numeric_consistency:.0%}")
    m8.metric("Mean Top Similarity", f"{res.mean_top_similarity:.2f}")

    st.caption(
        "Quality metrics (groundedness, citation validity, unsupported claim rate, and "
        "numeric consistency) are averaged over non-abstained answerable responses only."
    )

    if artifact.details:
        rows = [
            {
                "ID": d.question_id,
                "Question": d.question,
                "Expected": "Answerable" if d.answerable else "Unanswerable",
                "Outcome": "Abstained" if d.is_abstained else "Answered",
                "Retrieval Hit": (
                    "Yes" if d.retrieval_hit is True else ("No" if d.retrieval_hit is False else "N/A")
                ),
                "Risk": d.risk_level,
                "Result": "PASS" if d.passed else "FAIL",
            }
            for d in artifact.details
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        with st.expander("Per-Question Details", expanded=False):
            for detail in artifact.details:
                status_label = "PASS" if detail.passed else "FAIL"
                st.markdown(f"**{detail.question_id} [{status_label}] — {detail.question}**")
                st.caption(
                    f"Category: `{detail.category}` | Expected: "
                    f"`{'Answerable' if detail.answerable else 'Unanswerable'}` | "
                    f"Outcome: `{'Abstained' if detail.is_abstained else 'Answered'}` | "
                    f"Risk: `{detail.risk_level}`"
                )
                if detail.failure_reason:
                    st.warning(detail.failure_reason)
                if detail.error:
                    st.error(detail.error)
                if detail.generated_answer:
                    st.write(f"Answer: {detail.generated_answer}")
                if detail.retrieved_sources:
                    src_summary = ", ".join(
                        f"{s['document']} (p.{s['page']}, {s['similarity']:.2f})"
                        for s in detail.retrieved_sources
                    )
                    st.caption(f"Retrieved: {src_summary}")
                st.divider()
