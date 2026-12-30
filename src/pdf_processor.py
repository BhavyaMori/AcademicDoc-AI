"""PDF text extraction and cleaning for university academic documents."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, FileNotDecryptedError, PdfReadError

from src.schemas import DocumentPage

DEFAULT_MIN_PAGE_TEXT_CHARS = 40
HASH_READ_BUFFER_SIZE = 65536

# Regex patterns for cleaning extracted PDF text while preserving academic structure.
_CONTROL_CHARS_RE = re.compile(r"[\x00\u200b\u200c\u200d\ufeff]")
_WRAPPED_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_WRAPPED_NUMERIC_RANGE_RE = re.compile(r"(\d)-\s*\n\s*(\d)")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_STRUCTURAL_LINE_START_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*[.)]?\s+"  # Numbered clauses: 1., 2.1, 3.2.1, 4)
    r"|[-•*◦▪]\s+"  # Bullet list items
    r"|[A-Za-z][.)]\s+"  # Lettered items: a), B.
    r"|\([0-9a-zA-ZivxIVX]+\)\s+"  # Parenthesized items: (i), (a), (1)
    r"|(?:Section|Clause|Rule|Article|Regulation|Chapter|Appendix)\s+\d+"
    r")",
    re.IGNORECASE,
)
_CLAUSE_HEADING_PREFIX_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)+[.)]?"  # Sub-clause numbers: 2.1, 2.2, 3.2.1
    r"|\d+[.)]"  # Top-level numbers: 1., 2)
    r"|(?:Section|Clause|Rule|Article|Regulation|Chapter|Appendix)\s+\d+(?:\.\d+)*[.)]?"
    r")\s+(.+)$",
    re.IGNORECASE,
)
_HEADING_MINOR_WORDS = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}
)
_MAX_HEADING_CHARS = 80
_MAX_HEADING_WORDS = 12


class PDFProcessingError(RuntimeError):
    """Base exception raised when a PDF cannot be validated or extracted."""


class InvalidPDFError(PDFProcessingError):
    """Raised when the path, extension, or document structure is invalid or empty."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when PyPDF cannot parse a corrupted or malformed PDF."""


class PasswordProtectedPDFError(PDFProcessingError):
    """Raised when a PDF is encrypted and requires a password to read."""


def calculate_file_hash(file_path: Path, buffer_size: int = HASH_READ_BUFFER_SIZE) -> str:
    """Compute a deterministic SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(buffer_size), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pdf_path(file_path: str | Path) -> Path:
    """Validate that the input path points to a readable, non-empty PDF file."""
    path = Path(file_path)

    if not path.exists():
        raise InvalidPDFError(f"PDF file not found: '{path}'.")

    if not path.is_file():
        raise InvalidPDFError(f"Path is not a file: '{path}'.")

    if path.suffix.lower() != ".pdf":
        raise InvalidPDFError(
            f"Unsupported file extension '{path.suffix or '(none)'}' for '{path.name}'. "
            "Only '.pdf' files are allowed."
        )

    if path.stat().st_size == 0:
        raise InvalidPDFError(f"PDF file is empty (0 bytes): '{path.name}'.")

    return path


def clean_extracted_text(raw_text: str) -> str:
    """Clean PDF extraction artifacts while preserving paragraphs and numbered clauses.

    Hyphenated line wraps are joined only when at least two ASCII letters precede the
    hyphen and at least two lowercase letters follow on the next line, avoiding damage
    to year ranges (e.g., ``2024-25``) or section labels.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = _CONTROL_CHARS_RE.sub("", text)

    # Fix words broken across lines with a hyphen, and keep numeric ranges intact.
    text = _WRAPPED_HYPHEN_RE.sub(r"\1\2", text)
    text = _WRAPPED_NUMERIC_RANGE_RE.sub(r"\1-\2", text)

    # Normalize horizontal whitespace line by line.
    normalized_lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(normalized_lines)

    # Collapse excessive blank lines into paragraph separators.
    text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()
    if not text:
        return ""

    # Join soft line wraps within paragraphs without flattening headings/clauses/lists.
    paragraphs = text.split("\n\n")
    cleaned_paragraphs: list[str] = []

    for paragraph in paragraphs:
        lines = [line for line in paragraph.split("\n") if line]
        if not lines:
            continue

        merged_lines: list[str] = [lines[0]]
        for next_line in lines[1:]:
            prev_line = merged_lines[-1]
            if _should_preserve_line_break(prev_line, next_line):
                merged_lines.append(next_line)
            else:
                merged_lines[-1] = f"{prev_line} {next_line}"

        cleaned_paragraphs.append("\n".join(merged_lines))

    return "\n\n".join(cleaned_paragraphs).strip()


def _is_numbered_heading_line(line: str) -> bool:
    """Return True if a line looks like a standalone numbered academic heading."""
    if len(line) > _MAX_HEADING_CHARS or line.endswith((",", "-", "—", "(", "/")):
        return False

    match = _CLAUSE_HEADING_PREFIX_RE.match(line)
    if not match:
        return False

    title = match.group(1).strip()
    words = title.split()
    if not words or len(words) > _MAX_HEADING_WORDS:
        return False

    if title.isupper():
        return True

    # Title-case heading (allowing minor words like 'of', 'and', 'for' in lowercase).
    alpha_words = [w.strip("()[]\"'") for w in words]
    alpha_words = [w for w in alpha_words if w and w[0].isalpha()]
    if not alpha_words:
        return False

    return all(
        w[0].isupper() or (idx > 0 and w.lower() in _HEADING_MINOR_WORDS)
        for idx, w in enumerate(alpha_words)
    )


def _should_preserve_line_break(prev_line: str, next_line: str) -> bool:
    """Decide whether a single newline represents structure rather than a soft wrap."""
    if _STRUCTURAL_LINE_START_RE.match(next_line):
        return True
    if prev_line.endswith((":", ";")):
        return True
    if prev_line.endswith((".", "?", "!")) and _STRUCTURAL_LINE_START_RE.match(prev_line):
        return True
    if _is_numbered_heading_line(prev_line) and (
        not next_line or not next_line[0].islower()
    ):
        return True
    return False


def _open_pdf_reader(path: Path) -> PdfReader:
    """Open a PDF with PyPDF and translate format/encryption errors clearly."""
    try:
        reader = PdfReader(str(path))
    except EmptyFileError as exc:
        raise InvalidPDFError(f"PDF file is empty or unreadable: '{path.name}'.") from exc
    except FileNotDecryptedError as exc:
        raise PasswordProtectedPDFError(
            f"PDF file is password-protected and cannot be read: '{path.name}'."
        ) from exc
    except PdfReadError as exc:
        raise CorruptedPDFError(
            f"PDF file appears corrupted or malformed ('{path.name}'): {exc}"
        ) from exc
    except OSError as exc:
        raise PDFProcessingError(
            f"Unable to open PDF file '{path.name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
        except Exception as exc:
            raise PasswordProtectedPDFError(
                f"PDF file is password-protected and cannot be decrypted: '{path.name}'."
            ) from exc

        if decrypt_status == 0:
            raise PasswordProtectedPDFError(
                f"PDF file is password-protected and requires a password: '{path.name}'."
            )

    try:
        page_count = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise PasswordProtectedPDFError(
            f"PDF file is password-protected and cannot be read: '{path.name}'."
        ) from exc
    except PdfReadError as exc:
        raise CorruptedPDFError(
            f"Unable to read pages from corrupted PDF '{path.name}': {exc}"
        ) from exc

    if page_count == 0:
        raise InvalidPDFError(f"PDF file contains no pages: '{path.name}'.")

    return reader


def _page_has_images(page: object) -> bool:
    """Safely check whether a PyPDF page contains embedded images."""
    try:
        images = getattr(page, "images", None)
        return bool(images and len(images) > 0)
    except Exception:
        return False


def _extract_page_warnings(
    doc_name: str,
    page_number: int,
    char_count: int,
    has_images: bool,
    min_page_text_chars: int,
) -> tuple[bool, list[str]]:
    """Evaluate extracted character count and produce actionable warnings."""
    warnings: list[str] = []

    if char_count == 0:
        if has_images:
            warnings.append(
                f"Page {page_number} of '{doc_name}' contains embedded image(s) with no "
                "selectable text. It appears to be a scanned/image-only page; OCR is not enabled."
            )
        else:
            warnings.append(
                f"Page {page_number} of '{doc_name}' yielded no extractable text. "
                "It may be blank or scanned/image-only; OCR is not enabled."
            )
        return True, warnings

    if char_count < min_page_text_chars:
        suffix = (
            " It also contains embedded image(s) and may be scanned."
            if has_images
            else " It may be a cover page, divider, or partially scanned page."
        )
        warnings.append(
            f"Page {page_number} of '{doc_name}' has insufficient extracted text "
            f"({char_count} characters; minimum threshold is {min_page_text_chars}).{suffix}"
        )
        return True, warnings

    return False, warnings


def extract_document_pages(
    file_path: str | Path,
    *,
    min_page_text_chars: int = DEFAULT_MIN_PAGE_TEXT_CHARS,
) -> list[DocumentPage]:
    """Validate a PDF and extract cleaned, page-numbered DocumentPage records.

    Args:
        file_path: Path to the academic PDF file.
        min_page_text_chars: Character threshold below which a page is flagged as low-text.

    Returns:
        Ordered list of DocumentPage dataclasses preserving 1-indexed page numbers.

    Raises:
        InvalidPDFError: If the file is missing, non-PDF, empty, or has zero pages.
        CorruptedPDFError: If the PDF structure cannot be parsed by PyPDF.
        PasswordProtectedPDFError: If the PDF requires a password.
        PDFProcessingError: If extraction fails on a page.
    """
    if min_page_text_chars < 0:
        raise ValueError("min_page_text_chars must be 0 or greater.")

    path = validate_pdf_path(file_path)
    doc_hash = calculate_file_hash(path)
    doc_name = path.name
    reader = _open_pdf_reader(path)

    extracted_pages: list[DocumentPage] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise PasswordProtectedPDFError(
                f"Cannot decrypt page {page_number} of '{doc_name}'."
            ) from exc
        except Exception as exc:
            raise PDFProcessingError(
                f"Failed to extract text from page {page_number} of '{doc_name}': {exc}"
            ) from exc

        cleaned_text = clean_extracted_text(raw_text)
        char_count = len(cleaned_text)
        has_images = _page_has_images(page) if char_count < min_page_text_chars else False
        is_low_text, warnings = _extract_page_warnings(
            doc_name=doc_name,
            page_number=page_number,
            char_count=char_count,
            has_images=has_images,
            min_page_text_chars=min_page_text_chars,
        )

        extracted_pages.append(
            DocumentPage(
                doc_name=doc_name,
                doc_hash=doc_hash,
                page_number=page_number,
                text=cleaned_text,
                char_count=char_count,
                is_low_text=is_low_text,
                warnings=warnings,
            )
        )

    return extracted_pages
