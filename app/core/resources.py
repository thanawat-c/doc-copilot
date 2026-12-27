from __future__ import annotations

import re
from dataclasses import dataclass

from openai import AsyncOpenAI, OpenAI
from psycopg_pool import ConnectionPool
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.config import LLMSettings, Settings


@dataclass
class AppResources:
    """เก็บทรัพยากรหนักที่โหลดครั้งเดียวตอนเปิดเซิร์ฟเวอร์แล้วแชร์ใช้ทุก Request"""
    cfg: Settings
    llm_cfg: LLMSettings
    pool: ConnectionPool
    embed_model: SentenceTransformer
    reranker: CrossEncoder
    openai_client: OpenAI
    async_openai_client: AsyncOpenAI
    code_pattern: re.Pattern[str]
    stopwords: frozenset[str]
