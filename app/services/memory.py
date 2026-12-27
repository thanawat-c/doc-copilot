from __future__ import annotations

from dataclasses import dataclass
import uuid

from fastapi import HTTPException, status


CREATE_CHAT_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    title TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_time
    ON chat_messages (session_id, created_at DESC);
"""


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


def ensure_chat_tables(conn) -> None:
    """สร้างตารางแชทอัตโนมัติตอนเปิดเซิร์ฟเวอร์ (ถ้ายังไม่มี)"""
    conn.execute(CREATE_CHAT_TABLES_SQL)


def get_or_create_session(
    conn,
    session_id: str | None,
    user_id: str,
    title_hint: str,
) -> str:
    """
    - ถ้าไม่ได้ส่ง session_id มา -> สร้างห้องแชทใหม่ผูกกับ user_id
    - ถ้าส่งมา -> ตรวจว่าเป็น UUID ถูกต้องและเป็นของ user_id นี้จริง (กัน IDOR)
    """
    if not session_id:
        title = title_hint.strip()[:80]
        row = conn.execute(
            """
            INSERT INTO chat_sessions (user_id, title)
            VALUES (%s, %s)
            RETURNING id::text
            """,
            (user_id, title),
        ).fetchone()
        return row[0]

    # ตรวจรูปแบบ UUID กัน SQL error
    try:
        parsed_id = str(uuid.UUID(session_id))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="รูปแบบ session_id ไม่ถูกต้อง",
        )

    row = conn.execute(
        "SELECT user_id FROM chat_sessions WHERE id = %s",
        (parsed_id,),
    ).fetchone()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ไม่พบห้องสนทนานี้",
        )

    if row[0] != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="ไม่มีสิทธิ์เข้าถึงห้องสนทนานี้",
        )

    return parsed_id


def get_recent_messages(conn, session_id: str, limit: int = 6) -> list[ChatMessage]:
    """ดึง N ข้อความล่าสุด แล้วกลับลำดับเป็น อดีต -> ปัจจุบัน"""
    rows = conn.execute(
        """
        SELECT role, content
        FROM chat_messages
        WHERE session_id = %s
        ORDER BY created_at DESC, id DESC
        LIMIT %s
        """,
        (session_id, limit),
    ).fetchall()

    # rows เรียงจากใหม่ไปเก่า จึงต้อง reversed ให้เป็นลำดับการคุยจริง
    return [ChatMessage(role=r[0], content=r[1]) for r in reversed(rows)]


def save_turn(conn, session_id: str, user_query: str, assistant_answer: str) -> None:
    """บันทึกคำถามและคำตอบ 1 รอบลงฐานข้อมูลพร้อมอัปเดตเวลาล่าสุด"""
    conn.execute(
        """
        INSERT INTO chat_messages (session_id, role, content)
        VALUES (%s, 'user', %s), (%s, 'assistant', %s)
        """,
        (session_id, user_query, session_id, assistant_answer),
    )
    conn.execute(
        "UPDATE chat_sessions SET updated_at = NOW() WHERE id = %s",
        (session_id,),
    )