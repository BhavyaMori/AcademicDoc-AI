"""Academic-structure-aware text chunking for extracted PDF pages."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.config import AppConfig, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.schemas import DocumentPage, TextChunk

# Matches academic clause / section headings at the start of a line.
_CLAUSE_HEADING_RE = re.compile(
    r"^(?:"
    r"(\d+(?:\.\d+){1,4})\b[^\n]{0,80}"  # e.g., 2.1 Attendance, 3.2.1 Condonation
    r"|((?:Section|Clause|Rule|Article|Regulation|Chapter|Appendix)\s+\d+(?:\.\d+)*)\b[^\n]{0,80}"
    r"|(\d+\.)\s+[A-Z][^\n]{0,80}"  # e.g., 3. Examination Policy
    r")",
    re.IGNORECASE,
)

# Matches sentence-ending punctuation followed by whitespace (avoiding common abbreviations).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_NON_BREAKING_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "no.",
    "sec.",
    "art.",
    "fig.",
    "vol.",
    "pg.",
    "pp.",
    "al.",
)
_WHITESPACE_NORMALIZE_RE = re.compile(r"\s+")
_MAX_SECTION_HINT_LEN = 80


def _resolve_chunking_params(
    *,
    config: AppConfig | None,
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> tuple[int, int]:
    """Resolve and validate chunk size and overlap from explicit args or config."""
    resolved_size = (
        chunk_size
        if chunk_size is not None
        else (config.chunk_size if config is not None else DEFAULT_CHUNK_SIZE)
    )
    resolved_overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else (config.chunk_overlap if config is not None else DEFAULT_CHUNK_OVERLAP)
    )

    if resolved_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0 (got {resolved_size}).")
    if resolved_overlap < 0:
        raise ValueError(f"chunk_overlap must be 0 or greater (got {resolved_overlap}).")
    if resolved_overlap >= resolved_size:
        raise ValueError(
            "chunk_overlap must be strictly smaller than chunk_size "
            f"(got overlap={resolved_overlap}, size={resolved_size})."
        )

    return resolved_size, resolved_overlap


def detect_section_hint(text: str) -> str | None:
    """Extract a concise numbered clause or section heading if present on a line."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _CLAUSE_HEADING_RE.match(line):
            return line[:_MAX_SECTION_HINT_LEN].strip()
    return None


def _split_paragraphs_and_clauses(page_text: str) -> list[str]:
    """Split a page into paragraph blocks, keeping numbered clause starts separate."""
    blocks: list[str] = []

    for raw_paragraph in re.split(r"\n{2,}", page_text):
        paragraph = raw_paragraph.strip()
        if not paragraph:
            continue

        lines = paragraph.split("\n")
        current_lines: list[str] = [lines[0].strip()]

        for raw_line in lines[1:]:
            line = raw_line.strip()
            if not line:
                continue
            if _CLAUSE_HEADING_RE.match(line) and current_lines:
                block = "\n".join(current_lines).strip()
                if block:
                    blocks.append(block)
                current_lines = [line]
            else:
                current_lines.append(line)

        trailing = "\n".join(current_lines).strip()
        if trailing:
            blocks.append(trailing)

    return blocks


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while avoiding breaks on abbreviations and clause numbers."""
    stripped = text.strip()
    if not stripped:
        return []

    raw_parts = _SENTENCE_SPLIT_RE.split(stripped)
    sentences: list[str] = []

    for part in raw_parts:
        candidate = part.strip()
        if not candidate:
            continue

        if sentences and _ends_with_abbreviation_or_decimal(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {candidate}"
        else:
            sentences.append(candidate)

    return sentences


def _ends_with_abbreviation_or_decimal(segment: str) -> bool:
    """Return True if segment ends with a common academic abbreviation or clause marker."""
    lower = segment.lower().rstrip()
    if any(lower.endswith(abbrev) for abbrev in _NON_BREAKING_ABBREVIATIONS):
        return True
    # Avoid breaking right after standalone numbered markers like "2." or "3.2."
    if re.search(r"\b\d+(?:\.\d+)*\.$", lower):
        return True
    return False


def _split_oversized_sentence(sentence: str, max_size: int) -> list[str]:
    """Split a single sentence longer than max_size on word boundaries (or chars as fallback)."""
    words = sentence.split()
    if not words:
        return []

    pieces: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        if len(word) > max_size:
            if current_words:
                pieces.append(" ".join(current_words))
                current_words = []
                current_len = 0
            for start in range(0, len(word), max_size):
                pieces.append(word[start : start + max_size])
            continue

        added_len = len(word) if not current_words else len(word) + 1
        if current_len + added_len <= max_size:
            current_words.append(word)
            current_len += added_len
        else:
            pieces.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)

    if current_words:
        pieces.append(" ".join(current_words))

    return pieces


def _expand_to_fitting_units(block: str, max_size: int) -> list[str]:
    """Return chunk-ready units guaranteed to be at most max_size characters each."""
    if len(block) <= max_size:
        return [block]

    units: list[str] = []
    sentences = split_sentences(block)

    for sentence in sentences:
        if len(sentence) <= max_size:
            units.append(sentence)
        else:
            units.extend(_split_oversized_sentence(sentence, max_size))

    return units


def _extract_overlap_tail(units: list[str], overlap_chars: int) -> list[str]:
    """Collect trailing units (or a word-boundary suffix) up to overlap_chars."""
    if overlap_chars <= 0 or not units:
        return []

    selected: list[str] = []
    total_len = 0

    for unit in reversed(units):
        sep_len = 1 if selected else 0
        if total_len + sep_len + len(unit) <= overlap_chars:
            selected.append(unit)
            total_len += sep_len + len(unit)
        else:
            if not selected:
                suffix = _word_boundary_suffix(unit, overlap_chars)
                if suffix:
                    selected.append(suffix)
            break

    selected.reverse()
    return selected


def _word_boundary_suffix(text: str, max_chars: int) -> str:
    """Return the trailing substring up to max_chars aligned cleanly to a word boundary."""
    if len(text) <= max_chars:
        return text.strip()

    tail = text[-max_chars:]
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        tail = tail[first_space + 1 :]
    return tail.strip()


def _join_units(units: list[str]) -> str:
    """Join chunk units using paragraph spacing when appropriate."""
    return "\n\n".join(unit.strip() for unit in units if unit.strip()).strip()


def _build_chunk_id(doc_hash: str, page_number: int, chunk_index: int) -> str:
    """Generate a unique, deterministic chunk ID tied to document, page, and order."""
    hash_prefix = doc_hash[:12] if doc_hash else "unknown"
    return f"{hash_prefix}_p{page_number:04d}_c{chunk_index:04d}"


def _chunk_single_page_text(
    page_text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, str | None]]:
    """Split a single page's text into (chunk_text, section_hint) tuples."""
    blocks = _split_paragraphs_and_clauses(page_text)
    units: list[str] = []
    for block in blocks:
        units.extend(_expand_to_fitting_units(block, chunk_size))

    if not units:
        return []

    raw_chunks: list[tuple[str, str | None]] = []
    current_units: list[str] = []
    running_section_hint: str | None = None
    chunk_section_hint: str | None = None

    for unit in units:
        unit_section = detect_section_hint(unit)
        candidate_text = _join_units([*current_units, unit])

        if not current_units:
            current_units = [unit]
            running_section_hint = unit_section or running_section_hint
            chunk_section_hint = running_section_hint
            continue

        if len(candidate_text) <= chunk_size:
            current_units.append(unit)
            if unit_section:
                running_section_hint = unit_section
                if chunk_section_hint is None:
                    chunk_section_hint = unit_section
            continue

        # Flush current chunk before starting the next one on this same page.
        flushed_text = _join_units(current_units)
        if flushed_text:
            raw_chunks.append((flushed_text, chunk_section_hint))

        # Preserve trailing context via overlap without splitting the incoming unit.
        overlap_units = _extract_overlap_tail(current_units, chunk_overlap)
        while overlap_units and len(_join_units([*overlap_units, unit])) > chunk_size:
            if len(overlap_units) > 1:
                overlap_units = overlap_units[1:]
            else:
                available = chunk_size - len(unit) - 2
                if available <= 0:
                    overlap_units = []
                else:
                    trimmed = _word_boundary_suffix(overlap_units[0], available)
                    overlap_units = [trimmed] if trimmed else []

        next_section_hint = unit_section or running_section_hint
        current_units = [*overlap_units, unit]
        running_section_hint = next_section_hint
        chunk_section_hint = next_section_hint

    final_text = _join_units(current_units)
    if final_text:
        raw_chunks.append((final_text, chunk_section_hint))

    return raw_chunks


def chunk_document_pages(
    pages: Sequence[DocumentPage],
    *,
    config: AppConfig | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split extracted DocumentPage objects into page-bound, ordered TextChunk objects.

    Text from different pages is never merged into the same chunk so that page-level
    citations remain exact.

    Args:
        pages: Ordered sequence of DocumentPage records from pdf_processor.
        config: Optional AppConfig supplying chunk_size and chunk_overlap.
        chunk_size: Optional override for maximum chunk length in characters.
        chunk_overlap: Optional override for overlap length in characters.

    Returns:
        Ordered list of unique, non-empty TextChunk dataclasses.
    """
    resolved_size, resolved_overlap = _resolve_chunking_params(
        config=config,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[TextChunk] = []
    seen_page_keys: set[tuple[str, int, str]] = set()
    chunk_index = 0

    for page in pages:
        page_text = (page.text or "").strip()
        if not page_text:
            continue

        page_chunks = _chunk_single_page_text(
            page_text=page_text,
            chunk_size=resolved_size,
            chunk_overlap=resolved_overlap,
        )

        for text, section_hint in page_chunks:
            cleaned = text.strip()
            if not cleaned:
                continue

            normalized_key = _WHITESPACE_NORMALIZE_RE.sub(" ", cleaned).lower()
            dedup_key = (page.doc_hash, page.page_number, normalized_key)
            if dedup_key in seen_page_keys:
                continue
            seen_page_keys.add(dedup_key)

            chunks.append(
                TextChunk(
                    chunk_id=_build_chunk_id(page.doc_hash, page.page_number, chunk_index),
                    doc_name=page.doc_name,
                    doc_hash=page.doc_hash,
                    page_number=page.page_number,
                    text=cleaned,
                    chunk_index=chunk_index,
                    char_count=len(cleaned),
                    section_hint=section_hint,
                )
            )
            chunk_index += 1

    return chunks
