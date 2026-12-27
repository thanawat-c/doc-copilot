from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from pypdf import PdfReader

from app.core.config import DocProfile
from app.services.text_utils import clean_text, extract_codes, normalize_code

TokenCounter = Callable[[str], int]

MULTI_SPACE_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")
LEADING_PAGE_NUM_RE = re.compile(r"^\d+\s+")
TRAILING_PAGE_NUM_RE = re.compile(r"\s+\d+$")


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    page_start: int
    page_end: int
    section_title: str | None
    content: str
    metadata: dict


def _clean_page_lines(raw_text: str) -> list[str]:
    normalized = clean_text(raw_text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    return [line for line in lines if line]


def _normalize_margin_signature(line: str) -> str:
    """ตัดเลขหน้าลอยๆ ที่หัวหรือท้ายบรรทัดออกเพื่อเทียบว่าบรรทัดนั้นซ้ำข้ามหน้าหรือไม่"""
    if line.isdigit():
        return ""
    sig = LEADING_PAGE_NUM_RE.sub("", line)
    sig = TRAILING_PAGE_NUM_RE.sub("", sig)
    return sig.strip()


def extract_and_clean_pdf(
    pdf_path: str,
    margin_lines: int = 3,
    min_pages: int = 5,
    repeat_ratio: float = 0.40,
) -> tuple[list[tuple[int, str]], list[str]]:
    """ดึงข้อความ PDF โดยคง \\n และตรวจจับ/ตัด header-footer ที่ซ้ำข้ามหน้าอัตโนมัติ"""
    reader = PdfReader(pdf_path)
    raw_pages: list[tuple[int, list[str]]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        lines = _clean_page_lines(page.extract_text() or "")
        if lines:
            raw_pages.append((page_num, lines))

    boilerplate_sigs: set[str] = set()
    if len(raw_pages) >= min_pages:
        doc_freq: Counter[str] = Counter()
        for _, lines in raw_pages:
            margin_candidates = lines[:margin_lines] + (
                lines[-margin_lines:] if len(lines) > margin_lines else []
            )
            page_sigs = {
                sig
                for line in margin_candidates
                if (sig := _normalize_margin_signature(line))
            }
            doc_freq.update(page_sigs)

        threshold = len(raw_pages) * repeat_ratio
        boilerplate_sigs = {sig for sig, count in doc_freq.items() if count >= threshold}

    cleaned_pages: list[tuple[int, str]] = []
    for page_num, lines in raw_pages:
        kept: list[str] = []
        n = len(lines)
        for idx, line in enumerate(lines):
            is_margin = idx < margin_lines or idx >= n - margin_lines
            if is_margin:
                sig = _normalize_margin_signature(line)
                if sig == "" or sig in boilerplate_sigs:
                    continue
            kept.append(line)

        if kept:
            page_text = BLANK_LINES_RE.sub("\n\n", "\n".join(kept)).strip()
            if page_text:
                cleaned_pages.append((page_num, page_text))

    return cleaned_pages, sorted(boilerplate_sigs)


def _merge_pages_with_spans(
    cleaned_pages: list[tuple[int, str]],
) -> tuple[str, list[tuple[int, int, int]]]:
    """รวมข้อความทุกหน้าเข้าด้วยกัน พร้อมบันทึกช่วงตัวอักษรของแต่ละหน้าไว้แมปเลขหน้ากลับ"""
    parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for i, (page_num, text) in enumerate(cleaned_pages):
        if i > 0:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        end = cursor + len(text)
        parts.append(text)
        page_spans.append((start, end, page_num))
        cursor = end

    return "".join(parts), page_spans


def _resolve_page_range(
    chunk_start: int,
    chunk_end: int,
    page_spans: list[tuple[int, int, int]],
) -> tuple[int, int]:
    pages = [
        page_num
        for span_start, span_end, page_num in page_spans
        if span_start < chunk_end and span_end > chunk_start
    ]
    if not pages:
        return (1, 1)
    return (min(pages), max(pages))


def _find_section_spans(
    full_text: str,
    section_patterns: tuple[str, ...],
    min_chunk_chars: int,
) -> list[tuple[int, int]]:
    if not full_text.strip():
        return []

    boundaries: set[int] = {0, len(full_text)}
    for pattern in section_patterns:
        for match in re.finditer(pattern, full_text):
            pos = match.start()
            if 0 < pos < len(full_text):
                boundaries.add(pos)

    points = sorted(boundaries)
    raw_spans: list[tuple[int, int]] = []
    for start, end in zip(points, points[1:]):
        segment = full_text[start:end]
        if segment.strip():
            ltrim = len(segment) - len(segment.lstrip())
            rtrim = len(segment) - len(segment.rstrip())
            raw_spans.append((start + ltrim, end - rtrim))

    # รวมเศษข้อความที่สั้นเกินไปเข้ากับก้อนถัดไป เพื่อไม่ทิ้งข้อมูลและไม่สร้างก้อนขยะ
    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(raw_spans):
        start, end = raw_spans[i]
        if (end - start) < min_chunk_chars and i + 1 < len(raw_spans):
            _, next_end = raw_spans[i + 1]
            raw_spans[i + 1] = (start, next_end)
        else:
            merged.append((start, end))
        i += 1
    return merged


def _extract_section_title(section_text: str, max_len: int = 140) -> str | None:
    lines = [line.strip() for line in section_text.split("\n") if line.strip()]
    if not lines:
        return None
    title = lines[0]
    # ถ้าบรรทัดแรกสั้นมาก (เช่น "แผนการเรียน") ให้ต่อบรรทัดที่สองเข้าไปให้บริบทครบ
    if len(title) < 25 and len(lines) > 1 and len(lines[1]) < 100:
        title = f"{title} {lines[1]}"
    if len(title) > max_len:
        cut = title[:max_len].rsplit(" ", 1)[0]
        title = cut if cut else title[:max_len]
    return title


def _split_spans_by_regex(
    full_text: str,
    start: int,
    end: int,
    sep_pattern: str,
) -> list[tuple[int, int]]:
    segment = full_text[start:end]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in re.finditer(sep_pattern, segment):
        part_end = match.start()
        if part_end > cursor:
            part_text = segment[cursor:part_end]
            if part_text.strip():
                ltrim = len(part_text) - len(part_text.lstrip())
                rtrim = len(part_text) - len(part_text.rstrip())
                spans.append((start + cursor + ltrim, start + part_end - rtrim))
        cursor = match.end()
    if cursor < len(segment):
        part_text = segment[cursor:]
        if part_text.strip():
            ltrim = len(part_text) - len(part_text.lstrip())
            rtrim = len(part_text) - len(part_text.rstrip())
            spans.append((start + cursor + ltrim, end - rtrim))
    return spans


def _atomic_spans(
    full_text: str,
    start: int,
    end: int,
    max_tokens: int,
    token_len: TokenCounter,
    separators: tuple[str, ...],
) -> list[tuple[int, int]]:
    """หั่นข้อความใหญ่เกินงบแบบ Recursive: ย่อหน้า -> บรรทัด -> ช่องว่าง -> ตัดตามตัวอักษร"""
    cur_tokens = token_len(full_text[start:end])
    if cur_tokens <= max_tokens:
        return [(start, end)]

    if not separators:
        est_chars = max(80, int((end - start) * max_tokens / max(cur_tokens, 1) * 0.85))
        pieces: list[tuple[int, int]] = []
        pos = start
        while pos < end:
            next_pos = min(end, pos + est_chars)
            while next_pos > pos + 1 and token_len(full_text[pos:next_pos]) > max_tokens:
                next_pos = pos + max(1, int((next_pos - pos) * 0.8))
            pieces.append((pos, next_pos))
            pos = next_pos
        return pieces

    parts = _split_spans_by_regex(full_text, start, end, separators[0])
    if len(parts) <= 1:
        return _atomic_spans(full_text, start, end, max_tokens, token_len, separators[1:])

    result: list[tuple[int, int]] = []
    for ps, pe in parts:
        result.extend(
            _atomic_spans(full_text, ps, pe, max_tokens, token_len, separators[1:])
        )
    return result


def _pack_spans(
    full_text: str,
    atomic: list[tuple[int, int]],
    max_tokens: int,
    overlap_tokens: int,
    token_len: TokenCounter,
) -> list[tuple[int, int]]:
    """รวมหน่วยย่อยเข้าเป็นก้อนขนาดไม่เกิน max_tokens พร้อม overlap ตามขอบบรรทัด/คำ"""
    packed: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []

    for span in atomic:
        if not cur:
            cur.append(span)
            continue

        if token_len(full_text[cur[0][0]:span[1]]) <= max_tokens:
            cur.append(span)
            continue

        # ก้อนเต็มแล้ว -> บันทึกแล้วถอยเก็บ tail เป็น overlap (บังคับทิ้ง cur[0] เสมอ)
        packed.append((cur[0][0], cur[-1][1]))

        overlap_start = len(cur)
        for i in range(len(cur) - 1, 0, -1):
            if token_len(full_text[cur[i][0]:cur[-1][1]]) <= overlap_tokens:
                overlap_start = i
            else:
                break

        cur = cur[overlap_start:]
        while cur and token_len(full_text[cur[0][0]:span[1]]) > max_tokens:
            cur.pop(0)
        cur.append(span)

    if cur:
        packed.append((cur[0][0], cur[-1][1]))
    return packed


def chunk_document(
    cleaned_pages: list[tuple[int, str]],
    source_name: str,
    profile: DocProfile,
    code_pattern: re.Pattern[str],
    token_len: TokenCounter,
    max_tokens: int = 450,
    overlap_tokens: int = 60,
    min_chunk_chars: int = 20,
) -> list[ChunkData]:
    """หั่นเอกสารตามโครงสร้าง + แนบ page_start/page_end, section_title และ metadata"""
    full_text, page_spans = _merge_pages_with_spans(cleaned_pages)
    section_spans = _find_section_spans(full_text, profile.section_patterns, min_chunk_chars)

    primary_re = (
        re.compile(profile.primary_code_pattern)
        if profile.primary_code_pattern
        else None
    )
    separators = (r"\n\n+", r"\n", r"[ \t]+")
    chunks: list[ChunkData] = []
    chunk_index = 0

    for sec_start, sec_end in section_spans:
        sec_text = full_text[sec_start:sec_end]
        section_title = _extract_section_title(sec_text)

        # ดึงรหัสเจ้าของหัวข้อจากช่วงต้นของ section (ทุกก้อนลูกจะสืบทอดค่าเดียวกัน)
        primary_code: str | None = None
        if primary_re:
            match = primary_re.search(sec_text[:250])
            if match:
                primary_code = normalize_code(match.group(1))

        # กันงบ token ไว้สำหรับ "passage: [เอกสาร: ... | หน้า X-Y | หัวข้อ: ...]\n"
        worst_prefix = f"passage: [เอกสาร: {source_name} | หน้า 999-999 | หัวข้อ: {section_title or ''}]\n"
        reserved = token_len(worst_prefix) + 12
        body_budget = max(120, max_tokens - reserved)
        safe_overlap = min(overlap_tokens, max(0, body_budget // 4))

        atomic = _atomic_spans(
            full_text, sec_start, sec_end, body_budget, token_len, separators
        )
        packed = _pack_spans(full_text, atomic, body_budget, safe_overlap, token_len)

        for cs, ce in packed:
            content = full_text[cs:ce].strip()
            if not content:
                continue
            page_start, page_end = _resolve_page_range(cs, ce, page_spans)
            codes = extract_codes(f"{section_title or ''} {content}", code_pattern)

            metadata: dict = {"codes": codes}
            if primary_code:
                metadata["primary_code"] = primary_code

            chunks.append(
                ChunkData(
                    chunk_index=chunk_index,
                    page_start=page_start,
                    page_end=page_end,
                    section_title=section_title,
                    content=content,
                    metadata=metadata,
                )
            )
            chunk_index += 1

    return chunks