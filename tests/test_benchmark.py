"""Unit tests for src.benchmark covering dataset loading, execution, metrics, and persistence."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.benchmark import (
    BenchmarkDataError,
    BenchmarkQuestion,
    BenchmarkRunner,
    ExpectedSource,
    load_benchmark_dataset,
    save_benchmark_results,
)
from src.config import AppConfig
from src.pipeline import QueryResult
from src.schemas import AnswerResponse, EvaluationReport, RetrievalResult, TextChunk


def _make_chunk(doc_name: str, page: int, chunk_id: str) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_name=doc_name,
        doc_hash=f"hash_{doc_name}",
        page_number=page,
        text="Minimum attendance requirement is 75 percent.",
        chunk_index=0,
        char_count=45,
    )


def _make_query_result(
    query: str,
    *,
    is_abstained: bool,
    doc_name: str = "regulations.pdf",
    page: int = 12,
    top_score: float = 0.88,
    groundedness: float = 0.90,
    citation_validity: float = 1.0,
    unsupported_rate: float = 0.0,
    numeric_consistency: float = 1.0,
    risk_level: str = "Low",
    error: str | None = None,
) -> QueryResult:
    chunk = _make_chunk(doc_name, page, f"cid_{page}")
    retrieval = RetrievalResult(
        query=query,
        scored_chunks=[] if is_abstained else [(chunk, top_score)],
        has_sufficient_context=not is_abstained,
        top_score=top_score,
        mean_score=0.0 if is_abstained else top_score,
        threshold_used=0.35,
        context_text="" if is_abstained else chunk.text,
        abstain_reason="Insufficient context." if is_abstained else None,
    )
    answer = AnswerResponse(
        query=query,
        answer=(
            "Insufficient supporting information."
            if is_abstained
            else "Minimum attendance is 75% [SOURCE 1]."
        ),
        is_abstained=is_abstained,
        cited_chunk_ids=[] if is_abstained else [chunk.chunk_id],
        model_name="gemini-3.5-flash-lite",
        abstention_reason="Insufficient context." if is_abstained else None,
        error=error,
    )
    report = EvaluationReport(
        query=query,
        is_abstained=is_abstained,
        retrieval_confidence=top_score,
        mean_retrieval_score=0.0 if is_abstained else top_score,
        groundedness_score=0.0 if is_abstained else groundedness,
        unsupported_claim_rate=0.0 if is_abstained else unsupported_rate,
        citation_validity_rate=0.0 if is_abstained else citation_validity,
        numeric_consistency_rate=0.0 if is_abstained else numeric_consistency,
        risk_level=risk_level,  # type: ignore[arg-type]
    )
    return QueryResult(query=query, retrieval=retrieval, answer=answer, evaluation=report)


class _FakePipeline:
    def __init__(self, responses: dict[str, QueryResult | Exception], config: AppConfig) -> None:
        self._responses = responses
        self.config = config

    def ask_question(self, query: str) -> QueryResult:
        outcome = self._responses[query]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _write_dataset(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_valid_dataset_and_validation_errors(tmp_path: Path) -> None:
    valid_path = _write_dataset(
        tmp_path / "valid.json",
        {
            "questions": [
                {
                    "id": "Q1",
                    "question": "Minimum attendance?",
                    "expected_answer": "75% minimum attendance.",
                    "answerable": True,
                    "expected_sources": [{"document": "regulations.pdf", "page": 12}],
                    "category": "attendance",
                },
                {
                    "id": "Q2",
                    "question": "Wi-Fi password?",
                    "expected_answer": "",
                    "answerable": False,
                    "expected_sources": [],
                    "category": "unanswerable",
                },
            ]
        },
    )
    loaded = load_benchmark_dataset(valid_path)
    assert len(loaded) == 2
    assert loaded[0].expected_sources == [ExpectedSource("regulations.pdf", 12)]
    assert loaded[1].answerable is False

    # Missing file
    with pytest.raises(BenchmarkDataError, match="not found"):
        load_benchmark_dataset(tmp_path / "missing.json")

    # Invalid JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(BenchmarkDataError, match="Failed to parse"):
        load_benchmark_dataset(bad_json)

    # Missing required fields
    missing_fields = _write_dataset(tmp_path / "missing_fields.json", [{"id": "Q1"}])
    with pytest.raises(BenchmarkDataError, match="missing required fields"):
        load_benchmark_dataset(missing_fields)

    # Duplicate question IDs
    dup_ids = _write_dataset(
        tmp_path / "dup.json",
        [
            {
                "id": "Q1",
                "question": "A?",
                "expected_answer": "",
                "answerable": False,
                "expected_sources": [],
                "category": "unanswerable",
            },
            {
                "id": "Q1",
                "question": "B?",
                "expected_answer": "",
                "answerable": False,
                "expected_sources": [],
                "category": "unanswerable",
            },
        ],
    )
    with pytest.raises(BenchmarkDataError, match="Duplicate"):
        load_benchmark_dataset(dup_ids)

    # Invalid expected source page
    bad_src = _write_dataset(
        tmp_path / "bad_src.json",
        [
            {
                "id": "Q1",
                "question": "A?",
                "expected_answer": "Ans",
                "answerable": True,
                "expected_sources": [{"document": "doc.pdf", "page": 0}],
                "category": "attendance",
            }
        ],
    )
    with pytest.raises(BenchmarkDataError, match="positive integer"):
        load_benchmark_dataset(bad_src)


def test_benchmark_runner_metrics_errors_and_abstentions(tmp_path: Path) -> None:
    questions = [
        BenchmarkQuestion(
            id="Q1",
            question="Attendance rule?",
            expected_answer="75% minimum attendance.",
            answerable=True,
            expected_sources=[ExpectedSource("regulations.pdf", 12)],
            category="attendance",
        ),
        BenchmarkQuestion(
            id="Q2",
            question="Grading scale?",
            expected_answer="Letter grades A to F.",
            answerable=True,
            expected_sources=[ExpectedSource("regulations.pdf", 20)],
            category="grading",
        ),
        BenchmarkQuestion(
            id="Q3",
            question="Hostel Wi-Fi password?",
            expected_answer="",
            answerable=False,
            expected_sources=[],
            category="unanswerable",
        ),
        BenchmarkQuestion(
            id="Q4",
            question="Cricket winner?",
            expected_answer="",
            answerable=False,
            expected_sources=[],
            category="unanswerable",
        ),
        BenchmarkQuestion(
            id="Q5",
            question="Broken query?",
            expected_answer="Ans",
            answerable=True,
            expected_sources=[ExpectedSource("regulations.pdf", 5)],
            category="examination",
        ),
    ]
    config = AppConfig(gemini_api_key="super-secret-key-should-not-persist")
    pipeline = _FakePipeline(
        {
            # Answerable, hit, Low risk -> pass
            "Attendance rule?": _make_query_result(
                "Attendance rule?",
                is_abstained=False,
                doc_name="regulations.pdf",
                page=12,
                top_score=0.90,
                groundedness=0.92,
                citation_validity=1.0,
                unsupported_rate=0.0,
                numeric_consistency=1.0,
                risk_level="Low",
            ),
            # Answerable, false abstention -> fail
            "Grading scale?": _make_query_result(
                "Grading scale?",
                is_abstained=True,
                top_score=0.25,
                risk_level="Medium",
            ),
            # Unanswerable, correctly abstained -> pass
            "Hostel Wi-Fi password?": _make_query_result(
                "Hostel Wi-Fi password?",
                is_abstained=True,
                top_score=0.10,
                risk_level="Medium",
            ),
            # Unanswerable, false answer -> fail
            "Cricket winner?": _make_query_result(
                "Cricket winner?",
                is_abstained=False,
                top_score=0.45,
                groundedness=0.50,
                citation_validity=0.5,
                unsupported_rate=0.5,
                numeric_consistency=1.0,
                risk_level="High",
            ),
            # Pipeline exception -> recorded safely
            "Broken query?": RuntimeError("Simulated pipeline failure"),
        },
        config=config,
    )

    runner = BenchmarkRunner(pipeline, evaluation_dir=tmp_path)
    artifact = runner.run_benchmark(questions, dataset_name="unit_test.json")
    result = artifact.result

    assert result.total_questions == 5
    assert result.answerable_count == 3
    assert result.unanswerable_count == 2
    assert result.retrieval_hit_rate == pytest.approx(1 / 2)  # Q1 hit, Q2 miss; Q5 errored
    assert result.abstention_accuracy == pytest.approx(1 / 2)  # Q3 abstained, Q4 answered
    assert result.false_abstention_rate == pytest.approx(1 / 3)  # Q2 false abstention
    # Non-abstained answerable metrics include Q1 only (not Q2 abstention or Q4 unanswerable).
    assert result.mean_groundedness == pytest.approx(0.92)
    assert result.mean_citation_validity == pytest.approx(1.0)
    assert result.mean_unsupported_claim_rate == pytest.approx(0.0)
    assert result.mean_numeric_consistency == pytest.approx(1.0)

    by_id = {d.question_id: d for d in artifact.details}
    assert by_id["Q1"].passed is True and by_id["Q1"].retrieval_hit is True
    assert by_id["Q2"].passed is False and "abstention" in (by_id["Q2"].failure_reason or "").lower()
    assert by_id["Q3"].passed is True
    assert by_id["Q4"].passed is False and "unanswerable" in (by_id["Q4"].failure_reason or "").lower()
    assert by_id["Q5"].passed is False and by_id["Q5"].error == "Simulated pipeline failure"

    # Persistence does not overwrite prior runs and never leaks secrets.
    path_1 = save_benchmark_results(artifact, evaluation_dir=tmp_path)
    path_2 = save_benchmark_results(artifact, evaluation_dir=tmp_path)
    assert path_1 != path_2
    assert path_1.is_file() and path_2.is_file()

    raw_saved = path_1.read_text(encoding="utf-8")
    assert "super-secret-key-should-not-persist" not in raw_saved
    parsed = json.loads(raw_saved)
    assert parsed["summary"]["total_questions"] == 5
    assert len(parsed["per_question_results"]) == 5


def test_empty_and_single_class_benchmark_edge_cases(tmp_path: Path) -> None:
    runner = BenchmarkRunner(_FakePipeline({}, config=AppConfig()), evaluation_dir=tmp_path)

    empty_artifact = runner.run_benchmark([])
    assert empty_artifact.result.total_questions == 0
    assert empty_artifact.result.retrieval_hit_rate is None
    assert empty_artifact.result.abstention_accuracy is None
    assert empty_artifact.result.false_abstention_rate is None
    assert empty_artifact.result.mean_groundedness == 0.0

    # Only unanswerable questions -> no answerable division by zero.
    unans_q = BenchmarkQuestion("U1", "Wi-Fi?", "", False, [], "unanswerable")
    unans_pipeline = _FakePipeline(
        {"Wi-Fi?": _make_query_result("Wi-Fi?", is_abstained=True, top_score=0.1, risk_level="Medium")},
        config=AppConfig(),
    )
    unans_artifact = BenchmarkRunner(unans_pipeline, evaluation_dir=tmp_path).run_benchmark([unans_q])
    assert unans_artifact.result.abstention_accuracy == 1.0
    assert unans_artifact.result.false_abstention_rate is None
    assert unans_artifact.result.retrieval_hit_rate is None

    # Only answerable questions -> abstention_accuracy is None.
    ans_q = BenchmarkQuestion(
        "A1", "Attendance?", "75%.", True, [ExpectedSource("regulations.pdf", 12)], "attendance"
    )
    ans_pipeline = _FakePipeline(
        {"Attendance?": _make_query_result("Attendance?", is_abstained=False)},
        config=AppConfig(),
    )
    ans_artifact = BenchmarkRunner(ans_pipeline, evaluation_dir=tmp_path).run_benchmark([ans_q])
    assert ans_artifact.result.abstention_accuracy is None
    assert ans_artifact.result.false_abstention_rate == 0.0
    assert ans_artifact.result.retrieval_hit_rate == 1.0


def test_shipped_benchmark_dataset_is_valid_json_and_matches_sample_handbook() -> None:
    dataset_path = Path("data") / "evaluation" / "benchmark_questions.json"
    questions = load_benchmark_dataset(dataset_path)

    assert len(questions) == 20
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    assert len(answerable) == 12
    assert len(unanswerable) == 8

    # Confirm all answerable items reference the real bundled fictional sample handbook.
    assert all(
        q.expected_sources
        and all(
            src.document == "academicdoc_ai_sample_student_handbook.pdf"
            and src.page in (2, 3)
            for src in q.expected_sources
        )
        for q in answerable
    )
    assert all("REPLACE_WITH_" not in q.expected_answer for q in questions)
    assert all(not q.expected_sources for q in unanswerable)

    categories = {q.category for q in questions}
    assert {
        "attendance",
        "examination",
        "academic_regulations",
        "grading",
        "deadlines",
        "numeric",
        "library",
        "unanswerable",
    }.issubset(categories)
