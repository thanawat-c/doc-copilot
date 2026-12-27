from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.core.resources import AppResources
from app.services.auth import UserContext, get_current_user
from app.services.memory import get_or_create_session

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("")
def list_sessions(
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> list[dict]:
    """คืนรายการห้องแชทล่าสุด 20 ห้องของผู้ใช้ที่ล็อกอินแล้ว (guest คืน [])"""
    if user.role == "guest":
        return []
    res: AppResources = request.app.state.res
    with res.pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT id::text, title, created_at, updated_at
            FROM chat_sessions
            WHERE user_id = %s
            ORDER BY updated_at DESC
            LIMIT 20
            """,
            (user.user_id,),
        ).fetchall()
    return [
        {
            "session_id": r[0],
            "title": r[1] or "",
            "created_at": r[2].isoformat(),
            "updated_at": r[3].isoformat(),
        }
        for r in rows
    ]


@router.get("/{session_id}/messages")
def get_session_messages(
    session_id: str,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> dict:
    """โหลดประวัติข้อความในห้องแชท (ตรวจสอบความเป็นเจ้าของด้วย user.user_id เสมอ)"""
    res: AppResources = request.app.state.res
    with res.pool.connection() as conn:
        sid = get_or_create_session(conn, session_id, user.user_id, "")
        rows = conn.execute(
            """
            SELECT id, role, content, created_at
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at ASC, id ASC
            """,
            (sid,),
        ).fetchall()
    return {
        "session_id": sid,
        "messages": [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "created_at": r[3].isoformat(),
            }
            for r in rows
        ],
    }


@router.delete("/{session_id}")
def delete_session(
    session_id: str,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> dict:
    """ลบห้องแชทและข้อความทั้งหมดในห้อง (ตรวจสอบความเป็นเจ้าของด้วย user.user_id เสมอ)"""
    res: AppResources = request.app.state.res
    with res.pool.connection() as conn:
        sid = get_or_create_session(conn, session_id, user.user_id, "")
        conn.execute(
            "DELETE FROM chat_sessions WHERE id = %s AND user_id = %s",
            (sid, user.user_id),
        )
        conn.commit()
    return {"ok": True, "session_id": sid}
