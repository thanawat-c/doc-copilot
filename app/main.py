from __future__ import annotations

import re
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from openai import AsyncOpenAI, OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.api.routes import auth, chat, health, sessions
from app.core.config import load_llm_settings, load_settings
from app.core.db import create_pool
from app.core.resources import AppResources
from app.services.memory import ensure_chat_tables
from app.services.text_utils import build_stopwords


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: โหลดโมเดลและเปิด DB Pool ครั้งเดียว | Shutdown: ปิดสายเชื่อมให้เรียบร้อย"""
    cfg = load_settings()
    llm_cfg = load_llm_settings()

    print("[Startup] กำลังเปิด PostgreSQL Connection Pool...")
    pool = create_pool(cfg.db_dsn, min_size=cfg.db_pool_min, max_size=cfg.db_pool_max)
    pool.open()
    with pool.connection() as conn:
        ensure_chat_tables(conn)
        conn.commit()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Startup] กำลังโหลดโมเดล Embedding และ Reranker บน {device}...")
    embed_model = SentenceTransformer(cfg.embed_model, device=device)
    reranker = CrossEncoder(cfg.rerank_model, device=device, max_length=512)
    if device == "mps":
        reranker.model.half()
    # Warm-up 1 ครั้งตอนเปิดเซิร์ฟเวอร์ เพื่อตัดเวลาคอมไพล์ MPS kernel ออกจากคำขอแรก
    embed_model.encode("query: warmup", normalize_embeddings=True)

    openai_client = OpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key,
        timeout=llm_cfg.timeout_sec,
    )
    async_openai_client = AsyncOpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key,
        timeout=llm_cfg.timeout_sec,
    )

    app.state.res = AppResources(
        cfg=cfg,
        llm_cfg=llm_cfg,
        pool=pool,
        embed_model=embed_model,
        reranker=reranker,
        openai_client=openai_client,
        async_openai_client=async_openai_client,
        code_pattern=re.compile(cfg.code_pattern_raw),
        stopwords=build_stopwords(cfg.stopwords_keep, cfg.stopwords_extra),
    )
    print("[Startup] DocCopilot API พร้อมรับคำขอแล้ว!")

    try:
        yield
    finally:
        print("[Shutdown] กำลังปิด client และ DB Pool...")
        await async_openai_client.close()
        openai_client.close()
        pool.close()


app = FastAPI(title="DocCopilot RAG API", version="0.2.0", lifespan=lifespan)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(sessions.router)
app.include_router(chat.router)
