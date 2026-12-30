"""Unit tests for src.pdf_processor using temporary generated PDFs."""

from pathlib import Path

import pytest

from src.pdf_processor import (
    CorruptedPDFError,
    InvalidPDFError,
    PasswordProtectedPDFError,
    calculate_file_hash,
    clean_extracted_text,
    extract_document_pages,
)


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(pages_lines: list[list[str]]) -> bytes:
    """Create a valid PDF 1.4 byte stream containing selectable Helvetica text."""
    objects: dict[int, bytes] = {}
    font_obj_id = 3

    page_ids: list[int] = []
    next_id = 4
    for lines in pages_lines:
        content_ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                content_ops.append(f"({escaped}) Tj")
            else:
                content_ops.append(f"T* ({escaped}) Tj")
        content_ops.append("ET")
        stream_data = "\n".join(content_ops).encode("latin-1")

        content_obj_id = next_id
        page_obj_id = next_id + 1
        next_id += 2

        objects[content_obj_id] = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        objects[page_obj_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(page_obj_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")
    objects[font_obj_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    header = b"%PDF-1.4\n"
    body = bytearray()
    offsets: dict[int, int] = {}

    for obj_id in sorted(objects):
        offsets[obj_id] = len(header) + len(body)
        body.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        body.extend(objects[obj_id])
        body.extend(b"\nendobj\n")

    xref_offset = len(header) + len(body)
    max_obj_id = max(objects)
    xref = [f"xref\n0 {max_obj_id + 1}\n", "0000000000 65535 f \n"]
    for obj_id in range(1, max_obj_id + 1):
        xref.append(f"{offsets[obj_id]:010d} 00000 n \n")

    trailer = (
        f"trailer\n<< /Size {max_obj_id + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    return header + bytes(body) + "".join(xref).encode("ascii") + trailer.encode("ascii")


def test_extract_valid_multipage_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "academic_regulations.pdf"
    pdf_bytes = _build_minimal_pdf(
        [
            [
                "2.1 Attendance Policy",
                "Students must maintain at least 75 percent attendance in every registered course.",
            ],
            [
                "3.1 Examination Eligibility",
                "A student with unresolved disciplinary dues cannot sit for final examinations.",
            ],
        ]
    )
    pdf_path.write_bytes(pdf_bytes)

    pages = extract_document_pages(pdf_path)

    assert len(pages) == 2
    assert [p.page_number for p in pages] == [1, 2]
    assert all(p.doc_name == "academic_regulations.pdf" for p in pages)
    assert all(p.doc_hash == calculate_file_hash(pdf_path) for p in pages)
    assert "75 percent attendance" in pages[0].text
    assert "final examinations" in pages[1].text
    assert all(p.char_count == len(p.text) for p in pages)
    assert all(not p.is_low_text for p in pages)


def test_document_hash_is_consistent(tmp_path: Path) -> None:
    pdf_path = tmp_path / "handbook.pdf"
    pdf_path.write_bytes(
        _build_minimal_pdf([["Student Handbook Section 1: General academic conduct guidelines."]])
    )

    first_run = extract_document_pages(pdf_path)
    second_run = extract_document_pages(pdf_path)

    assert first_run[0].doc_hash == second_run[0].doc_hash
    assert len(first_run[0].doc_hash) == 64


def test_invalid_extension_raises_error(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Not a PDF document", encoding="utf-8")

    with pytest.raises(InvalidPDFError, match="Unsupported file extension"):
        extract_document_pages(txt_path)


def test_missing_pdf_raises_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"

    with pytest.raises(InvalidPDFError, match="not found"):
        extract_document_pages(missing)


def test_empty_zero_byte_pdf_raises_error(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")

    with pytest.raises(InvalidPDFError, match="empty"):
        extract_document_pages(empty_pdf)


def test_zero_page_pdf_raises_error(tmp_path: Path) -> None:
    zero_page_pdf = tmp_path / "zero_pages.pdf"
    content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n111\n%%EOF\n"
    )
    zero_page_pdf.write_bytes(content)

    with pytest.raises(InvalidPDFError, match="no pages"):
        extract_document_pages(zero_page_pdf)


def test_corrupted_pdf_raises_error(tmp_path: Path) -> None:
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nthis is not valid pdf content")

    with pytest.raises(CorruptedPDFError, match="corrupted"):
        extract_document_pages(corrupt_pdf)


def test_low_text_and_blank_page_detection(tmp_path: Path) -> None:
    pdf_path = tmp_path / "mixed_pages.pdf"
    pdf_path.write_bytes(
        _build_minimal_pdf(
            [
                [""],
                ["Cover Page"],
                [
                    "4.2 Condonation Policy: Medical condonation may allow attendance down to 65 percent."
                ],
            ]
        )
    )

    pages = extract_document_pages(pdf_path, min_page_text_chars=40)

    assert len(pages) == 3
    assert pages[0].is_low_text is True
    assert pages[0].warnings
    assert "scanned" in pages[0].warnings[0].lower()

    assert pages[1].is_low_text is True
    assert pages[1].warnings
    assert "insufficient extracted text" in pages[1].warnings[0].lower()

    assert pages[2].is_low_text is False
    assert pages[2].warnings == []


def test_password_protected_pdf_raises_error(tmp_path: Path) -> None:
    pypdf = pytest.importorskip("pypdf")
    raw_pdf = tmp_path / "plain.pdf"
    raw_pdf.write_bytes(
        _build_minimal_pdf([["Confidential examination committee policy details."]])
    )

    writer = pypdf.PdfWriter(clone_from=str(raw_pdf))
    writer.encrypt("secret123")
    encrypted_pdf = tmp_path / "encrypted.pdf"
    with encrypted_pdf.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(PasswordProtectedPDFError, match="password"):
        extract_document_pages(encrypted_pdf)


def test_clean_extracted_text_handles_wrapping_and_clauses() -> None:
    raw = (
        "2.1 Attend-\nance Policy\r\n"
        "Students   must maintain   75%   attend-\nance in the 2024-\n25 session.\n\n\n"
        "2.2 Condonation Rule\n"
        "Medical certificates must be submitted within 7 working days."
    )

    cleaned = clean_extracted_text(raw)

    assert "Attendance Policy" in cleaned
    assert "75% attendance" in cleaned
    assert "2024-25" in cleaned
    assert "\n\n2.2 Condonation Rule\n" in cleaned
    assert "   " not in cleaned


def test_clean_extracted_text_preserves_numbered_headings_and_joins_wrapped_prose() -> None:
    raw = (
        "2.1 Attendance Policy\n"
        "Students must maintain at least 75% attendance.\n\n"
        "2.2 Condonation Rule\n"
        "Medical certificates must be submitted within 7 working days.\n\n"
        "3.2.1 Medical Leave and Condonation\n"
        "All requests require dean approval.\n\n"
        "4.1 Students applying for re-evaluation must submit\n"
        "the completed form before the deadline.\n\n"
        "- First bullet item\n"
        "- Second bullet item"
    )

    cleaned = clean_extracted_text(raw)

    assert "2.1 Attendance Policy\nStudents must maintain at least 75% attendance." in cleaned
    assert (
        "2.2 Condonation Rule\nMedical certificates must be submitted within 7 working days."
        in cleaned
    )
    assert "3.2.1 Medical Leave and Condonation\nAll requests require dean approval." in cleaned
    assert (
        "4.1 Students applying for re-evaluation must submit "
        "the completed form before the deadline."
        in cleaned
    )
    assert "- First bullet item\n- Second bullet item" in cleaned
