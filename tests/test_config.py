from __future__ import annotations

import unittest
from dataclasses import replace

from app.core.config import (
    ConfigError,
    LLMSettings,
    Settings,
    validate_settings,
)


def _make_base_settings(**overrides) -> Settings:
    """สร้าง Settings ตัวอย่างแบบไม่พึ่งไฟล์ .env เพื่อให้รันบน CI ได้เสมอ"""
    base = Settings(
        app_env="development",
        db_dsn="postgresql://user:pass@localhost:5433/doccopilot",
        jwt_secret_key="dev-secret",
        cookie_secure=False,
        embed_model="intfloat/multilingual-e5-small",
        embed_dim=384,
        embed_max_tokens=512,
        rerank_model="BAAI/bge-reranker-v2-m3",
        chunk_max_tokens=450,
        chunk_overlap_tokens=60,
        min_chunk_chars=20,
        header_margin_lines=3,
        header_repeat_ratio=0.40,
        header_min_pages=5,
        code_pattern_raw=r"(?<![A-Za-z0-9])[A-Za-z]{2,6}-?\d{2,5}(?![A-Za-z0-9])",
        stopwords_keep=frozenset({"ไม่", "ห้าม"}),
        stopwords_extra=frozenset({"ครับ", "ค่ะ"}),
        retrieval_top_k=20,
        rerank_top_k=3,
        neighbor_window=1,
        rrf_k=60,
        rrf_weight_vector=1.0,
        rrf_weight_keyword=1.0,
        rrf_weight_metadata=1.2,
        db_pool_min=1,
        db_pool_max=5,
    )
    return replace(base, **overrides)


def _make_base_llm_settings(**overrides) -> LLMSettings:
    base = LLMSettings(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="fake-test-api-key-1234567890",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-3.5-flash-lite",
        rewrite_model="gemini-3.5-flash-lite",
        enable_query_rewrite=True,
        timeout_sec=30.0,
        reasoning_effort="none",
        rewrite_reasoning_effort="none",
        max_retries=0,
    )
    return replace(base, **overrides)


class TestConfigValidation(unittest.TestCase):
    def test_1_invalid_app_env_raises_config_error(self) -> None:
        settings = _make_base_settings(app_env="prod")
        llm_settings = _make_base_llm_settings()

        with self.assertRaises(ConfigError) as ctx:
            validate_settings(settings, llm_settings)

        self.assertIn("APP_ENV", str(ctx.exception))

    def test_2_production_weak_secret_and_insecure_cookie_reports_both(self) -> None:
        settings = _make_base_settings(
            app_env="production",
            jwt_secret_key="dev-secret",
            cookie_secure=False,
        )
        llm_settings = _make_base_llm_settings()

        with self.assertRaises(ConfigError) as ctx:
            validate_settings(settings, llm_settings)

        err_msg = str(ctx.exception)
        self.assertIn("JWT_SECRET_KEY", err_msg)
        self.assertIn("COOKIE_SECURE", err_msg)

    def test_3_development_allows_default_secret_and_insecure_cookie(self) -> None:
        settings = _make_base_settings(
            app_env="development",
            jwt_secret_key="dev-secret",
            cookie_secure=False,
        )
        llm_settings = _make_base_llm_settings()

        validate_settings(settings, llm_settings)

    def test_4_production_passes_when_all_security_settings_valid(self) -> None:
        settings = _make_base_settings(
            app_env="production",
            db_dsn="postgresql://produser:prodpass@db.internal:5432/doccopilot",
            jwt_secret_key="s3cr3t-pr0d-k3y-w1th-m0r3-th4n-32-ch4rs!!",
            cookie_secure=True,
        )
        llm_settings = _make_base_llm_settings(api_key="valid-prod-llm-api-key")

        validate_settings(settings, llm_settings)


if __name__ == "__main__":
    unittest.main()
