from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from app.core.resources import AppResources

router = APIRouter()

FRONTEND_INDEX = Path(__file__).resolve().parents[3] / "frontend" / "index.html"


@router.get("/")
def serve_chat_ui() -> FileResponse:
    """เสิร์ฟหน้าเว็บแชทจาก Origin เดียวกับ API (ไม่ติดปัญหา CORS)"""
    return FileResponse(FRONTEND_INDEX)


@router.get("/health")
def health_check(request: Request) -> dict:
    """ตรวจความพร้อมของ API และฐานข้อมูล PostgreSQL"""
    res: AppResources = request.app.state.res
    with res.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
            cur.fetchone()
    return {
        "status": "ok",
        "embed_model": res.cfg.embed_model,
        "rerank_model": res.cfg.rerank_model,
        "llm_primary": res.llm_cfg.primary_model,
    }
