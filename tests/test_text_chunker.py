"""Unit tests for src.text_chunker."""

import pytest

from src.config import AppConfig
from src.schemas import DocumentPage
from src.text_chunker import chunk_document_pages, detect_section_hint, split_sentences


def _make_page(
    text: str,
    *,
    doc_name: str = "regulations.pdf",
    doc_hash: str = "abcdef1234567890",
    page_number: int = 1,
) -> DocumentPage:
    return DocumentPage(
        doc_name=doc_name,
        doc_hash=doc_hash,
        page_number=page_number,
        text=text,
        char_count=len(text),
    )


def test_normal_paragraph_splitting_and_metadata_preservation() -> None:
    text = (
        "Students registered for undergraduate programs must complete core coursework "
        "in the prescribed sequence before enrolling in final-year capstone projects.\n\n"
        "Academic advisors review registration requests each semester to verify credit "
        "loads and prerequisite completion prior to the add-drop deadline."
    )
    page = _make_page(text, doc_name="handbook.pdf", doc_hash="112233445566aabb", page_number=4)

    chunks = chunk_document_pages([page], chunk_size=180, chunk_overlap=30)

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.doc_name == "handbook.pdf" for c in chunks)
    assert all(c.doc_hash == "112233445566aabb" for c in chunks)
    assert all(c.page_number == 4 for c in chunks)
    assert all(c.char_count == len(c.text) for c in chunks)
    assert all(c.char_count > 0 for c in chunks)


def test_chunk_size_enforcement_including_long_single_paragraph() -> None:
    long_text = " ".join(
        f"Clause sentence {i} defines university examination submission procedures clearly."
        for i in range(1, 20)
    )
    page = _make_page(long_text)
    max_size = 200

    chunks = chunk_document_pages([page], chunk_size=max_size, chunk_overlap=40)

    assert len(chunks) > 3
    assert all(len(c.text) <= max_size for c in chunks)


def test_configurable_overlap_carries_context_across_chunks() -> None:
    text = (
        "Sentence one explains the standard attendance threshold of seventy-five percent. "
        "Sentence two explains that lab sessions carry separate attendance tracking. "
        "Sentence three explains how medical condonation requests are submitted online. "
        "Sentence four explains the dean review deadline before semester exams begin."
    )
    page = _make_page(text)

    chunks_with_overlap = chunk_document_pages([page], chunk_size=190, chunk_overlap=90)
    chunks_without_overlap = chunk_document_pages([page], chunk_size=190, chunk_overlap=0)

    assert len(chunks_with_overlap) >= 2
    assert len(chunks_without_overlap) >= 2

    # Confirm second chunk repeats trailing sentence content from the first chunk.
    assert "Sentence two" in chunks_with_overlap[0].text
    assert "Sentence two" in chunks_with_overlap[1].text
    assert "Sentence two" not in chunks_without_overlap[1].text


def test_numbered_clause_preservation_and_section_hint() -> None:
    text = (
        "2.1 Minimum Attendance\n"
        "All students must maintain a minimum of 75% attendance in lectures.\n\n"
        "3.2.1 Medical Condonation\n"
        "Students with verified medical emergencies may apply for condonation down to 65%."
    )
    page = _make_page(text, page_number=7)

    chunks = chunk_document_pages([page], chunk_size=130, chunk_overlap=25)

    assert len(chunks) == 2
    assert "2.1 Minimum Attendance" in chunks[0].text
    assert "75% attendance" in chunks[0].text
    assert chunks[0].section_hint == "2.1 Minimum Attendance"

    assert "3.2.1 Medical Condonation" in chunks[1].text
    assert "65%" in chunks[1].text
    assert chunks[1].section_hint == "3.2.1 Medical Condonation"


def test_unique_chunk_ids_across_pages_and_documents() -> None:
    pages = [
        _make_page("Rule 1.1 First document page one policy text.", doc_hash="aaa111bbb222", page_number=1),
        _make_page("Rule 1.2 First document page two policy text.", doc_hash="aaa111bbb222", page_number=2),
        _make_page("Rule 2.1 Second document page one policy text.", doc_hash="ccc333ddd444", page_number=1),
    ]

    chunks = chunk_document_pages(pages, chunk_size=200, chunk_overlap=20)
    chunk_ids = [c.chunk_id for c in chunks]

    assert len(chunk_ids) == len(set(chunk_ids)) == 3
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_no_cross_page_chunk_merging() -> None:
    page_one = _make_page("PAGE_ONE_UNIQUE_TOKEN attendance rule summary.", page_number=1)
    page_two = _make_page("PAGE_TWO_UNIQUE_TOKEN examination rule summary.", page_number=2)

    chunks = chunk_document_pages([page_one, page_two], chunk_size=800, chunk_overlap=150)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert "PAGE_ONE_UNIQUE_TOKEN" in chunks[0].text
    assert "PAGE_TWO_UNIQUE_TOKEN" not in chunks[0].text

    assert chunks[1].page_number == 2
    assert "PAGE_TWO_UNIQUE_TOKEN" in chunks[1].text
    assert "PAGE_ONE_UNIQUE_TOKEN" not in chunks[1].text


def test_empty_and_whitespace_pages_are_skipped() -> None:
    pages = [
        _make_page("", page_number=1),
        _make_page("   \n\n\t  ", page_number=2),
        _make_page("4.5 Grading Scale defines letter grades and GPA values.", page_number=3),
    ]

    chunks = chunk_document_pages(pages, chunk_size=200, chunk_overlap=20)

    assert len(chunks) == 1
    assert chunks[0].page_number == 3
    assert chunks[0].chunk_index == 0


def test_uses_app_config_defaults_and_rejects_invalid_params() -> None:
    config = AppConfig(chunk_size=120, chunk_overlap=20)
    page = _make_page(
        "Attendance records are audited monthly by faculty advisors. "
        "Late submissions require written justification from the department chair. "
        "Final grade sheets are published two weeks after examination week. "
        "Re-evaluation requests must be filed within ten working days. "
        "Supplementary exam fees apply to all eligible re-test candidates."
    )

    chunks = chunk_document_pages([page], config=config)

    assert len(chunks) >= 3
    assert all(len(c.text) <= 120 for c in chunks)

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document_pages([page], chunk_size=100, chunk_overlap=100)


def test_duplicate_chunks_on_same_page_are_suppressed() -> None:
    repeated_clause = "3.4 Conduct Rule: Students must carry university identification cards."
    page = _make_page(f"{repeated_clause}\n\n{repeated_clause}")

    chunks = chunk_document_pages([page], chunk_size=75, chunk_overlap=0)

    assert len(chunks) == 1
    assert chunks[0].text == repeated_clause


def test_sentence_splitting_and_section_hint_helpers() -> None:
    text = "See Sec. 4.2 for details. Dr. Rao must approve requests. Exams start Monday."
    sentences = split_sentences(text)

    assert len(sentences) == 3
    assert sentences[0] == "See Sec. 4.2 for details."
    assert sentences[1] == "Dr. Rao must approve requests."
    assert detect_section_hint("4.5 Examination Appeals\nStudents may appeal.") == (
        "4.5 Examination Appeals"
    )
