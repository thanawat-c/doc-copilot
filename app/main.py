from __future__ import annotations

import re
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from openai import AsyncOpenAI, OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.api.routes import auth, chat, health, sessions
from app.core.config import load_llm_settings, load_settings, validate_settings
from app.core.db import create_pool
from app.core.resources import AppResources
from app.services.memory import ensure_chat_tables
from app.services.text_utils import build_stopwords

import logging
import time
import uuid
from fastapi import Request

from app.core.logging import log_event, request_id_ctx, setup_logging

setup_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: โหลดโมเดลและเปิด DB Pool ครั้งเดียว | Shutdown: ปิดสายเชื่อมให้เรียบร้อย"""
    cfg = load_settings()
    llm_cfg = load_llm_settings()
    validate_settings(cfg, llm_cfg)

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
        max_retries=llm_cfg.max_retries,
    )
    async_openai_client = AsyncOpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key,
        timeout=llm_cfg.timeout_sec,
        max_retries=llm_cfg.max_retries,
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


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    # ถ้า Client/Proxy ส่ง X-Request-ID มาให้ใช้ต่อ ถ้าไม่มีให้สุ่มใหม่
    req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:8]}"
    token = request_id_ctx.set(req_id)
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        log_event(
            "http_request_error",
            level=logging.ERROR,
            method=request.method,
            path=request.url.path,
            duration_ms=duration_ms,
        )
        raise
    else:
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        # ส่งบัตรคิวกลับไปใน Header ด้วย เผื่อผู้ใช้แคปมาแจ้งบั๊ก
        response.headers["X-Request-ID"] = req_id
        log_event(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response
    finally:
        # เคลียร์กระเป๋าเสื้อหลังจบ Request เสมอ
        request_id_ctx.reset(token)