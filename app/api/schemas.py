from __future__ import annotations

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="คำถามที่ต้องการค้นหาจากเอกสาร",
    )
    use_rewrite: bool = Field(
        default=True,
        description="เปิดใช้งาน Query Rewriting ก่อนค้นหาหรือไม่",
    )
    session_id: str | None = Field(
        default=None,
        description="UUID ของห้องแชทเดิม (เว้นว่างเพื่อสร้างห้องใหม่)",
    )


class CitationResponse(BaseModel):
    doc_no: int
    filename: str
    page_label: str
    section_title: str | None
    quote: str


class AskResponse(BaseModel):
    session_id: str
    user_role: str
    original_query: str
    search_query: str
    was_rewritten: bool
    is_sufficient: bool
    answer: str
    citations: list[CitationResponse]
    model_used: str
    used_fallback: bool
    retrieval_ms: float
    llm_ms: float
