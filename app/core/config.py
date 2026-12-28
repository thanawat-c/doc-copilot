from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from app.core.logging import log_event

load_dotenv()

VALID_APP_ENVS = {"development", "production", "test"}
INSECURE_SECRET_VALUES = {
    "",
    "dev-secret",
    "dev-secret-change-me",
    "dev-only-insecure-secret-please-set-env",
    "change-this-to-a-long-random-secret",
    "วางค่าที่สุ่มได้จากคำสั่งด้านบนตรงนี้",
    "changeme",
    "change-me",
    "secret",
    "your-secret-key",
}


class ConfigError(RuntimeError):
    """โยน error ทันทีตอนสตาร์ทเมื่อตั้งค่าไม่ครบหรือไม่ปลอดภัย"""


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
    app_env: str
    db_dsn: str
    jwt_secret_key: str
    cookie_secure: bool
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
        app_env=os.getenv("APP_ENV", "development").strip().lower(),
        db_dsn=_require_env("DB_DSN"),
        jwt_secret_key=os.getenv("JWT_SECRET_KEY", "").strip(),
        cookie_secure=_env_bool("COOKIE_SECURE", False),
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


def validate_settings(
    settings: Settings,
    llm_settings: LLMSettings | None = None,
) -> None:
    """ตรวจสอบความถูกต้องและความปลอดภัยของค่าตั้งต้นแบบ Fail-Fast ตอนเปิดเซิร์ฟเวอร์"""
    errors: list[str] = []
    env = (settings.app_env or "").strip().lower()

    # 1. เช็กชื่อ environment ป้องกันพิมพ์ผิด เช่น "prod"
    if env not in VALID_APP_ENVS:
        errors.append(
            f"APP_ENV='{settings.app_env}' ไม่ถูกต้อง (ต้องเป็นหนึ่งใน {sorted(VALID_APP_ENVS)})"
        )

    # 2. เช็กฐานข้อมูลและ LLM API Key (ทุกโหมดยกเว้น unit test ที่ไม่ได้ต่อ DB)
    if env != "test":
        db_url = (settings.db_dsn or "").strip()
        if not db_url.startswith(("postgresql://", "postgres://")):
            errors.append("DB_DSN ต้องตั้งค่าและขึ้นต้นด้วย postgresql://")

        if llm_settings is not None:
            api_key = (llm_settings.api_key or "").strip()
            if not api_key or api_key == "your-api-key-here":
                errors.append("LLM_API_KEY ห้ามว่างหรือใช้ค่าตัวอย่าง")

    # 3. กฎเข้มงวดเฉพาะโหมด Production
    jwt_secret = (settings.jwt_secret_key or "").strip()
    is_weak_secret = (
        jwt_secret.lower() in INSECURE_SECRET_VALUES or len(jwt_secret) < 32
    )

    if env == "production":
        if is_weak_secret:
            errors.append(
                "JWT_SECRET_KEY ในโหมด production ห้ามใช้ค่าเริ่มต้นและต้องยาวอย่างน้อย 32 ตัวอักษร"
            )
        if not settings.cookie_secure:
            errors.append(
                "COOKIE_SECURE ในโหมด production ต้องเป็น true (บังคับส่ง Cookie ผ่าน HTTPS)"
            )
    elif env == "development" and is_weak_secret:
        # โหมด dev ยอมให้รันต่อได้ แต่พ่น Warning ลง JSON Log เตือนไว้
        log_event(
            "config_warning",
            level=logging.WARNING,
            app_env=env,
            detail="กำลังใช้ JWT_SECRET_KEY สำหรับ development (ห้ามใช้ขึ้น production)",
        )

    if errors:
        bullet_list = "\n  - ".join(errors)
        raise ConfigError(f"การตั้งค่าระบบไม่ผ่านเกณฑ์ (APP_ENV={env}):\n  - {bullet_list}")