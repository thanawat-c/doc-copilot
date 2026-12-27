from __future__ import annotations

import re

from pythainlp.corpus import thai_stopwords
from pythainlp.tokenize import word_tokenize

ALNUM_THAI_RE = re.compile(r"[\u0E00-\u0E7Fa-zA-Z0-9]+")


def build_stopwords(
    keep_words: frozenset[str],
    extra_words: frozenset[str],
) -> frozenset[str]:
    """ใช้ชุดมาตรฐานจาก pythainlp เป็นฐาน แล้วคืนคำสำคัญที่ห้ามตัด + เติมคำเฉพาะโดเมน"""
    base = frozenset(w.lower() for w in thai_stopwords())
    return (base - keep_words) | extra_words


def clean_text(text: str) -> str:
    """ทำความสะอาดข้อความที่แกะจาก PDF (แก้คำที่ฟอนต์/OCR เพี้ยน เช่น Al -> AI)"""
    text = re.sub(r"(?<![A-Za-z])Al(?![A-Za-z])", "AI", text)
    return text


def normalize_code(raw: str) -> str:
    """แปลงรหัสให้เป็นมาตรฐานเดียว เช่น 'INT-270' -> 'int270'"""
    return raw.lower().replace("-", "")


def _tokenize_segment(segment: str) -> list[str]:
    cleaned: list[str] = []
    for token in word_tokenize(segment, engine="newmm", keep_whitespace=False):
        cleaned.extend(ALNUM_THAI_RE.findall(token.lower()))
    return cleaned


def tokenize_thai(text: str, code_pattern: re.Pattern[str]) -> list[str]:
    """รักษารหัส (เช่น INT270, SKU-123) ให้เป็น 1 คำเต็มๆ ก่อนส่งข้อความไทยให้ pythainlp"""
    cleaned: list[str] = []
    cursor = 0
    for match in code_pattern.finditer(text):
        before = text[cursor:match.start()]
        if before:
            cleaned.extend(_tokenize_segment(before))
        cleaned.append(normalize_code(match.group(0)))
        cursor = match.end()
    if cursor < len(text):
        cleaned.extend(_tokenize_segment(text[cursor:]))
    return cleaned


def extract_codes(text: str, code_pattern: re.Pattern[str]) -> list[str]:
    """ดึงรายการรหัสทั้งหมดแบบไม่ซ้ำและเรียงตามลำดับที่เจอ"""
    found = [normalize_code(m.group(0)) for m in code_pattern.finditer(text)]
    return list(dict.fromkeys(found))


def build_query_tokens(
    text: str,
    code_pattern: re.Pattern[str],
    stopwords: frozenset[str],
) -> list[str]:
    """ตัดคำ กรอง stopwords และลบคำซ้ำโดยยังรักษาลำดับคำ"""
    tokens = [t for t in tokenize_thai(text, code_pattern) if t not in stopwords]
    return list(dict.fromkeys(tokens))


def build_tsquery(tokens: list[str]) -> str:
    """ประกอบเป็น 'คำ1 | คำ2' เฉพาะ token ที่ผ่านการกรองตัวอักษรแล้ว"""
    safe = [t for t in tokens if ALNUM_THAI_RE.fullmatch(t)]
    return " | ".join(safe)


def format_chunk_for_model(
    source: str,
    page_start: int,
    page_end: int,
    section_title: str | None,
    content: str,
) -> str:
    """เติม contextual prefix ให้ Embedding และ Reranker เห็นบริบทครบทุกก้อน"""
    page_label = (
        f"หน้า {page_start}"
        if page_start == page_end
        else f"หน้า {page_start}-{page_end}"
    )
    meta_parts = [f"เอกสาร: {source}", page_label]
    if section_title:
        meta_parts.append(f"หัวข้อ: {section_title}")
    return f"[{' | '.join(meta_parts)}]\n{content}"