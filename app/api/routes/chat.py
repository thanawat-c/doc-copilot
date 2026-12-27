from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import AskRequest, AskResponse, CitationResponse
from app.core.resources import AppResources
from app.services.auth import UserContext, get_current_user
from app.services.memory import get_or_create_session, get_recent_messages, save_turn
from app.services.rag import generate_answer, rewrite_query, stream_answer
from app.services.retrieval import ChunkHit, retrieve_context

router = APIRouter(tags=["chat"])


def _run_retrieval_sync(
    res: AppResources,
    search_query: str,
    access_roles: list[str],
) -> list[ChunkHit]:
    """ฟังก์ชันดึงข้อมูลแบบ sync เพื่อส่งไปรันใน Thread แยก ไม่ให้บล็อก Event Loop"""
    cfg = res.cfg
    with res.pool.connection() as conn:
        return retrieve_context(
            conn=conn,
            embed_model=res.embed_model,
            reranker=res.reranker,
            query=search_query,
            access_roles=access_roles,
            code_pattern=res.code_pattern,
            stopwords=res.stopwords,
            retrieval_top_k=cfg.retrieval_top_k,
            rerank_top_k=cfg.rerank_top_k,
            neighbor_window=cfg.neighbor_window,
            rrf_k=cfg.rrf_k,
            rrf_weight_vector=cfg.rrf_weight_vector,
            rrf_weight_keyword=cfg.rrf_weight_keyword,
            rrf_weight_metadata=cfg.rrf_weight_metadata,
        )


def _prepare_session_and_history(
    res: AppResources,
    session_id: str | None,
    user_id: str,
    query: str,
) -> tuple[str, list]:
    """สร้างหรือตรวจสอบห้องแชท (กัน IDOR) และดึงประวัติล่าสุด 6 ข้อความ"""
    with res.pool.connection() as conn:
        sid = get_or_create_session(conn, session_id, user_id, query)
        conn.commit()
        history = get_recent_messages(conn, sid, limit=6)
    return sid, history


def _save_turn_sync(
    res: AppResources,
    session_id: str,
    user_query: str,
    assistant_answer: str,
) -> None:
    """บันทึกคำถามและคำตอบ 1 รอบลงฐานข้อมูลพร้อม commit"""
    with res.pool.connection() as conn:
        save_turn(conn, session_id, user_query, assistant_answer)
        conn.commit()


def _format_sse(event: str, data: dict) -> str:
    """จัดรูปแบบข้อความตามมาตรฐาน Server-Sent Events (SSE)"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _summarize_sources(hits: list[ChunkHit]) -> list[dict]:
    sources: list[dict] = []
    for idx, h in enumerate(hits, start=1):
        page_label = (
            f"หน้า {h.page_start}"
            if h.page_start == h.page_end
            else f"หน้า {h.page_start}-{h.page_end}"
        )
        sources.append(
            {
                "doc_no": idx,
                "filename": h.filename,
                "page_label": page_label,
                "section_title": h.section_title,
            }
        )
    return sources


@router.post("/ask", response_model=AskResponse)
async def ask(
    body: AskRequest,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> AskResponse:
    """Endpoint แบบตอบ JSON เต็มก้อน (ใช้ Structured Outputs + Quote ยืนยัน)"""
    res: AppResources = request.app.state.res
    print(f"[Audit] user={user.user_id} role={user.role} allowed={user.allowed_roles}")

    sid, history = await asyncio.to_thread(
        _prepare_session_and_history, res, body.session_id, user.user_id, body.query
    )

    if body.use_rewrite:
        search_query, was_rewritten = await asyncio.to_thread(
            rewrite_query, res.openai_client, res.llm_cfg, body.query, history
        )
    else:
        search_query, was_rewritten = body.query, False

    t0 = time.perf_counter()
    hits = await asyncio.to_thread(_run_retrieval_sync, res, search_query, user.allowed_roles)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    try:
        gen = await asyncio.to_thread(
            generate_answer, res.openai_client, res.llm_cfg, body.query, hits, history
        )
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"LLM ล้มเหลว: {err}") from err

    await asyncio.to_thread(_save_turn_sync, res, sid, body.query, gen.answer.answer)

    return AskResponse(
        session_id=sid,
        user_role=user.role,
        original_query=body.query,
        search_query=search_query,
        was_rewritten=was_rewritten,
        is_sufficient=gen.answer.is_sufficient,
        answer=gen.answer.answer,
        citations=[
            CitationResponse(
                doc_no=c.doc_no,
                filename=c.filename,
                page_label=c.page_label,
                section_title=c.section_title,
                quote=c.quote,
            )
            for c in gen.verified_citations
        ],
        model_used=gen.model_used,
        used_fallback=gen.used_fallback,
        retrieval_ms=round(retrieval_ms, 1),
        llm_ms=round(gen.latency_ms, 1),
    )


@router.post("/ask/stream")
async def ask_stream(
    body: AskRequest,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> StreamingResponse:
    """Endpoint แบบ SSE Streaming ทยอยส่งสถานะ แหล่งข้อมูล และคำตอบทีละคำ"""
    res: AppResources = request.app.state.res
    print(f"[Audit] user={user.user_id} role={user.role} allowed={user.allowed_roles}")

    sid, history = await asyncio.to_thread(
        _prepare_session_and_history, res, body.session_id, user.user_id, body.query
    )

    async def event_generator() -> AsyncIterator[str]:
        yield _format_sse(
            "meta",
            {
                "session_id": sid,
                "user_id": user.user_id,
                "user_role": user.role,
                "allowed_roles": user.allowed_roles,
            },
        )

        if body.use_rewrite:
            yield _format_sse("status", {"step": "rewrite", "message": "กำลังปรับปรุงคำค้นหา..."})
            search_query, was_rewritten = await asyncio.to_thread(
                rewrite_query, res.openai_client, res.llm_cfg, body.query, history
            )
        else:
            search_query, was_rewritten = body.query, False

        yield _format_sse(
            "rewrite",
            {
                "original_query": body.query,
                "search_query": search_query,
                "was_rewritten": was_rewritten,
            },
        )

        yield _format_sse("status", {"step": "retrieve", "message": "กำลังค้นหาเอกสารที่เกี่ยวข้อง..."})
        t0 = time.perf_counter()
        hits = await asyncio.to_thread(_run_retrieval_sync, res, search_query, user.allowed_roles)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

        yield _format_sse(
            "sources",
            {"count": len(hits), "retrieval_ms": retrieval_ms, "items": _summarize_sources(hits)},
        )

        yield _format_sse("status", {"step": "generate", "message": "กำลังเรียบเรียงคำตอบ..."})
        collected: list[str] = []
        completed_ok = False
        async for evt in stream_answer(
            res.async_openai_client, res.llm_cfg, body.query, hits, history
        ):
            if evt["event"] == "delta":
                collected.append(evt["data"].get("text", ""))
            elif evt["event"] == "done":
                completed_ok = True
            yield _format_sse(evt["event"], evt["data"])

        if completed_ok and not await request.is_disconnected():
            final_answer = "".join(collected).strip()
            if final_answer:
                await asyncio.to_thread(_save_turn_sync, res, sid, body.query, final_answer)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # บอก Nginx/Proxy ใน Production ห้ามกักข้อมูลไว้ก่อนส่ง
        },
    )
