from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class DocProfile:
    """โปรไฟล์กฎการแบ่งหัวข้อและสกัด metadata แยกตามประเภทเอกสาร
    หมายเหตุ: ในระบบองค์กรขนาดใหญ่มักย้ายค่านี้ไปเก็บเป็นไฟล์ YAML/JSON ภายนอก
    """
    section_patterns: tuple[str, ...]
    primary_code_pattern: str | None = None


DOC_PROFILES: dict[str, DocProfile] = {
    "general": DocProfile(
        section_patterns=(
            r"(?m)^(?=\d+\.\s+\S)",
        ),
        primary_code_pattern=None,
    ),
    "curriculum": DocProfile(
        section_patterns=(
            r"(?m)(?<=\s)(?=รหัสวิชา\s*:)|^(?=รหัสวิชา\s*:)",
            r"(?m)(?<=\s)(?=แผนการเรียน\s+ภาคการศึกษาที่)|^(?=แผนการเรียน\s+ภาคการศึกษาที่)",
            r"(?m)^(?=\d+\.\s+\S)",
        ),
        primary_code_pattern=r"รหัสวิชา\s*:\s*([A-Za-z]{2,6}-?\d{2,5})",
    ),
}


@dataclass(frozen=True)
class Settings:
    db_dsn: str
    embed_model: str
    embed_dim: int
    embed_max_tokens: int
    rerank_model: str
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    min_chunk_chars: int
    header_margin_lines: int
    header_repeat_ratio: float
    header_min_pages: int
    code_pattern_raw: str
    stopwords_keep: frozenset[str]
    stopwords_extra: frozenset[str]
    retrieval_top_k: int
    rerank_top_k: int
    neighbor_window: int
    rrf_k: int
    rrf_weight_vector: float
    rrf_weight_keyword: float
    rrf_weight_metadata: float
    db_pool_min: int
    db_pool_max: int


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"ไม่พบค่า environment variable ที่จำเป็น: {name} (ตรวจไฟล์ .env)")
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_set(name: str, default: str = "") -> frozenset[str]:
    raw = os.getenv(name, default)
    return frozenset(item.strip().lower() for item in raw.split(",") if item.strip())

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

def load_settings() -> Settings:
    return Settings(
        db_dsn=_require_env("DB_DSN"),
        embed_model=os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small").strip(),
        embed_dim=_env_int("EMBED_DIM", 384),
        embed_max_tokens=_env_int("EMBED_MAX_TOKENS", 512),
        rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip(),
        chunk_max_tokens=_env_int("CHUNK_MAX_TOKENS", 450),
        chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 60),
        min_chunk_chars=_env_int("MIN_CHUNK_CHARS", 20),
        header_margin_lines=_env_int("HEADER_MARGIN_LINES", 3),
        header_repeat_ratio=_env_float("HEADER_REPEAT_RATIO", 0.40),
        header_min_pages=_env_int("HEADER_MIN_PAGES", 5),
        code_pattern_raw=os.getenv(
            "CODE_PATTERN",
            r"(?<![A-Za-z0-9])[A-Za-z]{2,6}-?\d{2,5}(?![A-Za-z0-9])",
        ).strip(),
        stopwords_keep=_env_set("STOPWORDS_KEEP", "ไม่,ห้าม,ก่อน,หลัง,ไม่มี,ไม่ใช่"),
        stopwords_extra=_env_set("STOPWORDS_EXTRA", "มั้ย,หน่อย,อะ,ครับ,ค่ะ,นะคะ"),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 20),
        rerank_top_k=_env_int("RERANK_TOP_K", 3),
        neighbor_window=_env_int("NEIGHBOR_WINDOW", 1),
        rrf_k=_env_int("RRF_K", 60),
        rrf_weight_vector=_env_float("RRF_WEIGHT_VECTOR", 1.0),
        rrf_weight_keyword=_env_float("RRF_WEIGHT_KEYWORD", 1.0),
        rrf_weight_metadata=_env_float("RRF_WEIGHT_METADATA", 1.2),
        db_pool_min=_env_int("DB_POOL_MIN", 1),
        db_pool_max=_env_int("DB_POOL_MAX", 5),
    )

@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    primary_model: str
    fallback_model: str | None
    rewrite_model: str
    enable_query_rewrite: bool
    timeout_sec: float
    reasoning_effort: str | None
    rewrite_reasoning_effort: str | None
    max_retries: int


def _env_effort(name: str, default: str | None) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in {"", "default"}:
        return None
    return val


def load_llm_settings() -> LLMSettings:
    primary = _require_env("LLM_PRIMARY_MODEL")
    fallback = os.getenv("LLM_FALLBACK_MODEL", "").strip() or None
    rewrite_raw = os.getenv("LLM_REWRITE_MODEL", "").strip()
    # ถ้าไม่ได้ตั้งชื่อโมเดล rewrite แยก ให้เลือกตัวสำรอง (ที่มักเร็วและถูกกว่า) ก่อนตัวหลัก
    rewrite_model = rewrite_raw or fallback or primary
    return LLMSettings(
        base_url=_require_env("LLM_BASE_URL"),
        api_key=_require_env("LLM_API_KEY"),
        primary_model=primary,
        fallback_model=fallback,
        rewrite_model=rewrite_model,
        enable_query_rewrite=_env_bool("ENABLE_QUERY_REWRITE", True),
        timeout_sec=_env_float("LLM_TIMEOUT_SEC", 30.0),
        reasoning_effort=_env_effort("LLM_REASONING_EFFORT", "none"),
        rewrite_reasoning_effort=_env_effort("LLM_REWRITE_REASONING_EFFORT", "none"),
        max_retries=_env_int("LLM_MAX_RETRIES", 0),
    )