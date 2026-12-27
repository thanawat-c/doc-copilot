from __future__ import annotations

from typing import AsyncIterator
from openai import AsyncOpenAI, OpenAI

import logging
import re
import time
from dataclasses import dataclass

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.config import LLMSettings, load_llm_settings, load_settings
from app.core.db import get_connection
from app.core.logging import log_event
from app.core.telemetry import TokenUsage
from app.services.retrieval import ChunkHit, retrieve_context
from app.services.text_utils import build_stopwords


# --- 1) แบบฟอร์มบังคับคำตอบจาก LLM (Structured Output Schema) ---
class CitationRef(BaseModel):
    doc_no: int = Field(description="หมายเลขเอกสาร [DOC X] ที่ใช้ตอบคำถามนี้")
    quote: str = Field(description="ข้อความสั้นๆ ที่ยกมาจากเอกสารนั้นเพื่อยืนยันคำตอบ")


class RAGAnswer(BaseModel):
    is_sufficient: bool = Field(
        description="true หากเอกสารที่ให้มามีข้อมูลเพียงพอตอบคำถาม, false หากไม่พบข้อมูลในเอกสาร"
    )
    answer: str = Field(
        description="คำตอบภาษาไทยที่อิงจากเอกสารเท่านั้น หากข้อมูลไม่พอให้แจ้งตรงๆ ว่าไม่พบในเอกสาร"
    )
    citations: list[CitationRef] = Field(
        default_factory=list,
        description="รายการอ้างอิงเฉพาะเอกสาร [DOC X] ที่ใช้ตอบจริง",
    )


@dataclass(frozen=True)
class VerifiedCitation:
    doc_no: int
    filename: str
    page_label: str
    section_title: str | None
    quote: str


@dataclass(frozen=True)
class GenerationResult:
    answer: RAGAnswer
    verified_citations: list[VerifiedCitation]
    model_used: str
    used_fallback: bool
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None


SYSTEM_PROMPT = """คุณคือผู้ช่วยตอบคำถามจากเอกสาร (DocCopilot)
กฎเหล็กที่ต้องปฏิบัติตามอย่างเคร่งครัด:
1. ตอบคำถามโดยอิงจากเนื้อหาใน <context> ที่ให้มาเท่านั้น ห้ามใช้ความรู้ภายนอกและห้ามเดาเพิ่มเอง
2. การพิจารณาความเพียงพอของข้อมูล:
   - หาก <context> มีข้อมูลตอบได้ครบถ้วน ให้ตั้ง is_sufficient = true และตอบให้ครบพร้อมอ้างอิง
   - หาก <context> มีข้อมูลตอบได้เพียงบางส่วนของคำถาม (เช่น ตอบวิชาบังคับก่อนได้ 1 ขั้น แต่ไม่พบข้อมูลขั้นถัดไป) ให้ตั้ง is_sufficient = true ตอบเฉพาะส่วนที่มีหลักฐานใน <context> พร้อมอ้างอิง และระบุชัดเจนในคำตอบว่าส่วนใดไม่พบข้อมูลในเอกสารที่ให้มา (ห้ามเดาเพิ่มเอง)
   - หาก <context> ไม่มีข้อมูลที่เกี่ยวข้องกับคำถามเลยแม้แต่น้อย ให้ตั้ง is_sufficient = false และตอบสั้นๆ ว่า "ไม่พบข้อมูลในเอกสารที่ให้มา" โดยไม่ใส่ citations
3. ทุกข้อมูลที่นำมาตอบต้องระบุหมายเลขอ้างอิง doc_no ให้ตรงกับ [DOC X] ที่อยู่ใน <context> เท่านั้น
4. ตอบเป็นภาษาไทยให้กระชับ อ่านง่าย และเป็นระเบียบ"""


def _page_label(hit: ChunkHit) -> str:
    if hit.page_start == hit.page_end:
        return f"หน้า {hit.page_start}"
    return f"หน้า {hit.page_start}-{hit.page_end}"


def build_context_block(hits: list[ChunkHit]) -> str:
    """เรียงเอกสารที่ค้นเจอแล้วแปะป้าย [DOC 1], [DOC 2], ... เพื่อให้ LLM อ้างอิงได้แม่นยำ"""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        header = f"[DOC {idx}] ไฟล์: {hit.filename} | {_page_label(hit)}"
        if hit.section_title:
            header += f" | หัวข้อ: {hit.section_title}"
        blocks.append(f"{header}\n{hit.content}")
    return "\n\n---\n\n".join(blocks)


def verify_citations(
    raw_citations: list[CitationRef],
    hits: list[ChunkHit],
) -> list[VerifiedCitation]:
    """ตรวจสอบว่า doc_no ที่ LLM อ้างมีอยู่จริง แล้วแมปกลับเป็นชื่อไฟล์และเลขหน้าจาก DB"""
    verified: list[VerifiedCitation] = []
    seen_doc_nos: set[int] = set()

    for ref in raw_citations:
        if 1 <= ref.doc_no <= len(hits) and ref.doc_no not in seen_doc_nos:
            hit = hits[ref.doc_no - 1]
            verified.append(
                VerifiedCitation(
                    doc_no=ref.doc_no,
                    filename=hit.filename,
                    page_label=_page_label(hit),
                    section_title=hit.section_title,
                    quote=ref.quote,
                )
            )
            seen_doc_nos.add(ref.doc_no)
    return verified


def _format_history(history: list | None, max_chars: int = 400) -> str:
    """จัดรูปแบบประวัติการสนทนาเป็น 'ผู้ใช้: ... / ผู้ช่วย: ...' พร้อมตัดความยาวคุม Token"""
    if not history:
        return ""
    lines: list[str] = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = str(item.get("content", "")).strip()
        else:
            role = getattr(item, "role", "")
            content = str(getattr(item, "content", "")).strip()
        if not content:
            continue
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + "..."
        label = "ผู้ใช้" if role == "user" else "ผู้ช่วย"
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def _build_user_message(
    context_block: str,
    query: str,
    history: list | None = None,
) -> str:
    """ประกอบ user prompt โดยแนบ <history> เฉพาะเมื่อมีประวัติการสนทนา"""
    history_text = _format_history(history)
    if history_text:
        return (
            f"<history>\n{history_text}\n</history>\n"
            "(หมายเหตุ: ใช้ <history> เพื่อเข้าใจบริบทความต่อเนื่องเท่านั้น "
            "ข้อเท็จจริงทั้งหมดต้องอ้างอิงจาก <context> เท่านั้น ห้ามแต่งข้อมูลนอก <context>)\n\n"
            f"<context>\n{context_block}\n</context>\n\n"
            f"คำถาม: {query}"
        )
    return f"<context>\n{context_block}\n</context>\n\nคำถาม: {query}"


def generate_answer(
    client: OpenAI,
    llm_cfg: LLMSettings,
    query: str,
    hits: list[ChunkHit],
    history: list | None = None,
    usage: TokenUsage | None = None,
) -> GenerationResult:
    """ส่ง Context เข้า LLM แบบ Structured Outputs พร้อมสลับ Fallback อัตโนมัติถ้าโมเดลหลักพัง"""
    if not hits:
        empty = RAGAnswer(
            is_sufficient=False,
            answer="ไม่พบเอกสารที่เกี่ยวข้องกับคำถามนี้ในระบบ",
            citations=[],
        )
        return GenerationResult(empty, [], "none", False, 0.0, 0, 0)

    context_block = build_context_block(hits)
    user_message = _build_user_message(context_block, query, history=history)

    # เรียงรายชื่อโมเดลที่จะลองยิง: ตัวหลักก่อน ถ้ามีตัวสำรองค่อยต่อท้าย
    models_to_try = [llm_cfg.primary_model]
    if llm_cfg.fallback_model and llm_cfg.fallback_model != llm_cfg.primary_model:
        models_to_try.append(llm_cfg.fallback_model)

    last_error: Exception | None = None
    for attempt, model_name in enumerate(models_to_try):
        t0 = time.perf_counter()
        try:
            extra_kwargs = (
                {"reasoning_effort": llm_cfg.reasoning_effort}
                if llm_cfg.reasoning_effort
                else {}
            )
            completion = client.beta.chat.completions.parse(
                model=model_name,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                response_format=RAGAnswer,
                **extra_kwargs,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise ValueError(f"โมเดล {model_name} ไม่ได้ส่งผลลัพธ์ตาม Schema ที่กำหนด")

            resp_usage = completion.usage
            if usage is not None and resp_usage is not None:
                usage.add(resp_usage.prompt_tokens, resp_usage.completion_tokens)
            verified = verify_citations(parsed.citations, hits) if parsed.is_sufficient else []

            return GenerationResult(
                answer=parsed,
                verified_citations=verified,
                model_used=model_name,
                used_fallback=(attempt > 0),
                latency_ms=elapsed_ms,
                prompt_tokens=resp_usage.prompt_tokens if resp_usage else None,
                completion_tokens=resp_usage.completion_tokens if resp_usage else None,
            )
        except Exception as err:
            last_error = err
            log_event(
                "llm_generate_error",
                level=logging.WARNING,
                model=model_name,
                reasoning_effort=llm_cfg.reasoning_effort,
                attempt=attempt + 1,
                error_type=type(err).__name__,
                error=str(err)[:200],
            )

    raise RuntimeError(f"โมเดลทั้งหมดล้มเหลว: {last_error}") from last_error

# --- 2) Query Rewriting ---
class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(
        description="คำถามที่ปรับคำให้ชัดเจนและตรงศัพท์เอกสารทางการมากขึ้น เพื่อใช้ค้นหาข้อมูล"
    )


REWRITE_SYSTEM_PROMPT = """คุณคือตัวช่วยปรับปรุงคำค้นหา (Query Rewriter) สำหรับระบบค้นหาเอกสารหลักสูตรมหาวิทยาลัย
กฎที่ต้องปฏิบัติตาม:
1. แปลงคำภาษาพูดให้ตรงศัพท์เอกสาร เช่น "เทอม 2" -> "ภาคการศึกษาที่ 2", "ปี 2" -> "ปีที่ 2", "สาย AI" -> "แผนการเรียน AI", "วิชาบังคับก่อน" -> "รายวิชาที่ต้องเรียนก่อนหน้า"
2. ห้ามเปลี่ยน ลบ หรือแปลรหัสวิชาและตัวย่อแผนการเรียนที่มีอยู่ในคำถามเดิม (เช่น INT270, AI, DS, DA, FE, BE, FS, UX ต้องคงตัวย่อเดิมไว้เป๊ะๆ)
3. แยกความหมายให้ชัด: หากถามถึงสายอาชีพ/สายการเรียนให้ใช้คำว่า "แผนการเรียน" เท่านั้น ห้ามใช้คำว่า "กลุ่มวิชา" หรือ "สาขาวิชา" แทน
4. ห้ามตอบคำถามเอง ให้คืนเฉพาะข้อความคำค้นหาที่ปรับแล้วใน 1 ประโยค"""


REWRITE_WITH_HISTORY_SYSTEM_PROMPT = """คุณคือตัวช่วยปรับปรุงคำค้นหา (Query Rewriter) สำหรับระบบค้นหาเอกสารหลักสูตรมหาวิทยาลัยแบบสนทนาต่อเนื่อง (Multi-turn)
กฎที่ต้องปฏิบัติตามอย่างเคร่งครัด:
1. หากคำถามล่าสุดอ้างถึงเรื่องก่อนหน้า (เช่น "วิชานั้น", "อันแรก", "แล้วกี่หน่วยกิต", "แล้วของอาจารย์ล่ะ") ให้เติมชื่อเต็มจากประวัติการสนทนาใน <history> ให้เป็นคำถามที่สมบูรณ์ในตัวเอง
2. หากคำถามล่าสุดเป็นการเปลี่ยนหัวข้อใหม่โดยไม่เกี่ยวกับประวัติ ให้คงคำถามล่าสุดไว้ตามเดิม ห้ามนำหัวข้อเก่ามาผสมเด็ดขาด
3. แปลงคำภาษาพูดให้ตรงศัพท์เอกสาร เช่น "เทอม 2" -> "ภาคการศึกษาที่ 2", "ปี 2" -> "ปีที่ 2", "สาย AI" -> "แผนการเรียน AI", "วิชาบังคับก่อน" -> "รายวิชาที่ต้องเรียนก่อนหน้า" และห้ามเปลี่ยน ลบ หรือแปลรหัสวิชาและตัวย่อแผนการเรียน (เช่น INT270, AI, DS, DA, FE, BE, FS, UX)
4. คืนเฉพาะประโยคคำถามที่แปลงแล้วเท่านั้น ห้ามตอบคำถามเอง"""


def rewrite_query(
    client: OpenAI,
    llm_cfg: LLMSettings,
    query: str,
    history: list | None = None,
    usage: TokenUsage | None = None,
) -> tuple[str, bool]:
    """ปรับคำถามให้ค้นเจอแม่นขึ้น (รองรับประวัติสนทนา Multi-turn) หากล้มเหลวให้คืนคำถามเดิม"""
    if not llm_cfg.enable_query_rewrite:
        return query, False

    history_text = _format_history(history)
    if history_text:
        system_prompt = REWRITE_WITH_HISTORY_SYSTEM_PROMPT
        user_content = f"<history>\n{history_text}\n</history>\n\nคำถามล่าสุด: {query}"
    else:
        system_prompt = REWRITE_SYSTEM_PROMPT
        user_content = query

    try:
        extra_kwargs = (
            {"reasoning_effort": llm_cfg.rewrite_reasoning_effort}
            if llm_cfg.rewrite_reasoning_effort
            else {}
        )
        try:
            completion = client.beta.chat.completions.parse(
                model=llm_cfg.rewrite_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                response_format=RewrittenQuery,
                **extra_kwargs,
            )
        except BadRequestError as err:
            if not extra_kwargs:
                raise
            log_event(
                "llm_reasoning_fallback",
                level=logging.WARNING,
                step="rewrite",
                model=llm_cfg.rewrite_model,
                reasoning_effort=llm_cfg.rewrite_reasoning_effort,
                error=str(err)[:200],
            )
            completion = client.beta.chat.completions.parse(
                model=llm_cfg.rewrite_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                response_format=RewrittenQuery,
            )
        resp_usage = completion.usage
        if usage is not None and resp_usage is not None:
            usage.add(resp_usage.prompt_tokens, resp_usage.completion_tokens)
        parsed = completion.choices[0].message.parsed
        if parsed and parsed.rewritten_query.strip():
            return parsed.rewritten_query.strip(), True
    except Exception as err:
        log_event(
            "llm_rewrite_error",
            level=logging.WARNING,
            model=llm_cfg.rewrite_model,
            reasoning_effort=llm_cfg.rewrite_reasoning_effort,
            error_type=type(err).__name__,
            error=str(err)[:200],
        )

    return query, False


# --- 3) Streaming Generation + Post-Stream Citation Verification ---
STREAM_SYSTEM_PROMPT = """คุณคือผู้ช่วยตอบคำถามจากเอกสาร (DocCopilot)
กฎเหล็กที่ต้องปฏิบัติตามอย่างเคร่งครัด:
1. ตอบคำถามโดยอิงจากเนื้อหาใน <context> ที่ให้มาเท่านั้น ห้ามใช้ความรู้ภายนอกและห้ามเดาเพิ่มเอง
2. การพิจารณาความเพียงพอของข้อมูล:
   - หาก <context> มีข้อมูลตอบได้ครบถ้วน ให้ตอบให้ครบพร้อมระบุป้ายอ้างอิง [DOC X]
   - หาก <context> มีข้อมูลตอบได้เพียงบางส่วนของคำถาม (เช่น ตอบวิชาบังคับก่อนได้ 1 ขั้น แต่ไม่พบข้อมูลขั้นถัดไป) ให้ตอบเฉพาะส่วนที่มีหลักฐานใน <context> พร้อมอ้างอิง [DOC X] และระบุชัดเจนในคำตอบว่าส่วนใดไม่พบข้อมูลในเอกสารที่ให้มา (ห้ามเดาเพิ่มเอง)
   - หาก <context> ไม่มีข้อมูลที่เกี่ยวข้องกับคำถามเลยแม้แต่น้อย ให้ตอบสั้นๆ ตรงๆ ว่า "ไม่พบข้อมูลในเอกสารที่ให้มา" โดยไม่ใส่ป้าย [DOC X]
3. ทุกครั้งที่นำข้อมูลจากเอกสารมาตอบ ให้ระบุป้ายอ้างอิง [DOC X] ท้ายประโยคหรือท้ายข้อให้ตรงกับหมายเลขใน <context> เท่านั้น
4. ตอบเป็นข้อความภาษาไทยธรรมดาที่กระชับ อ่านง่าย และเป็นระเบียบ ห้ามตอบในรูปแบบ JSON"""

DOC_REF_RE = re.compile(r"\[DOC\s*(\d+)\]")


def extract_verified_citations_from_text(
    answer_text: str,
    hits: list[ChunkHit],
) -> list[dict]:
    """แกะป้าย [DOC X] จากคำตอบที่สตรีมเสร็จแล้ว แล้วแมปกลับเป็นไฟล์และเลขหน้าจริงจาก DB"""
    verified: list[dict] = []
    seen: set[int] = set()
    for match in DOC_REF_RE.finditer(answer_text):
        doc_no = int(match.group(1))
        if 1 <= doc_no <= len(hits) and doc_no not in seen:
            hit = hits[doc_no - 1]
            verified.append(
                {
                    "doc_no": doc_no,
                    "filename": hit.filename,
                    "page_label": _page_label(hit),
                    "section_title": hit.section_title,
                }
            )
            seen.add(doc_no)
    return verified


async def stream_answer(
    async_client: AsyncOpenAI,
    llm_cfg: LLMSettings,
    query: str,
    hits: list[ChunkHit],
    history: list | None = None,
    usage: TokenUsage | None = None,
) -> AsyncIterator[dict]:
    """ทยอยส่งคำตอบจาก LLM ทีละชิ้น พร้อมสลับโมเดลสำรองอัตโนมัติ (เฉพาะก่อนส่งตัวแรก)"""
    if not hits:
        msg = "ไม่พบเอกสารที่เกี่ยวข้องกับคำถามนี้ในระบบ"
        yield {"event": "delta", "data": {"text": msg}}
        yield {
            "event": "done",
            "data": {"model_used": "none", "used_fallback": False, "latency_ms": 0.0, "citations": []},
        }
        return

    context_block = build_context_block(hits)
    user_message = _build_user_message(context_block, query, history=history)

    models_to_try = [llm_cfg.primary_model]
    if llm_cfg.fallback_model and llm_cfg.fallback_model != llm_cfg.primary_model:
        models_to_try.append(llm_cfg.fallback_model)

    last_error: Exception | None = None
    for attempt, model_name in enumerate(models_to_try):
        t0 = time.perf_counter()
        emitted_any = False
        collected: list[str] = []
        stream_prompt_tokens = 0
        stream_completion_tokens = 0
        try:
            extra_kwargs = (
                {"reasoning_effort": llm_cfg.reasoning_effort}
                if llm_cfg.reasoning_effort
                else {}
            )
            try:
                stream = await async_client.chat.completions.create(
                    model=model_name,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": STREAM_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    stream=True,
                    stream_options={"include_usage": True},
                    **extra_kwargs,
                )
            except BadRequestError as err:
                if not extra_kwargs:
                    raise
                log_event(
                    "llm_reasoning_fallback",
                    level=logging.WARNING,
                    step="stream",
                    model=model_name,
                    reasoning_effort=llm_cfg.reasoning_effort,
                    error=str(err)[:200],
                )
                stream = await async_client.chat.completions.create(
                    model=model_name,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": STREAM_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    stream=True,
                    stream_options={"include_usage": True},
                )
            async for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    # เก็บยอดสะสมล่าสุดของสตรีมนี้ไว้ชั่วคราว (Gemini ส่ง cumulative มาทุก chunk)
                    stream_prompt_tokens = int(chunk_usage.prompt_tokens or 0)
                    stream_completion_tokens = int(chunk_usage.completion_tokens or 0)
                if not chunk.choices:
                    continue
                delta_text = chunk.choices[0].delta.content
                if delta_text:
                    emitted_any = True
                    collected.append(delta_text)
                    yield {"event": "delta", "data": {"text": delta_text}}

            elapsed_ms = (time.perf_counter() - t0) * 1000
            full_text = "".join(collected)
            citations = extract_verified_citations_from_text(full_text, hits)
            yield {
                "event": "done",
                "data": {
                    "model_used": model_name,
                    "used_fallback": attempt > 0,
                    "latency_ms": round(elapsed_ms, 1),
                    "citations": citations,
                },
            }
            return
        except Exception as err:
            last_error = err
            log_event(
                "llm_stream_error",
                level=logging.WARNING,
                model=model_name,
                reasoning_effort=llm_cfg.reasoning_effort,
                attempt=attempt + 1,
                emitted_any=emitted_any,
                error_type=type(err).__name__,
                error=str(err)[:200],
            )
            if emitted_any:
                # เริ่มส่งคำตอบไปแล้ว สลับโมเดลกลางประโยคไม่ได้ -> แจ้ง error ให้ฝั่ง client รู้
                yield {"event": "error", "data": {"message": f"สตรีมขัดข้องกลางทาง: {err}"}}
                return
            if attempt + 1 < len(models_to_try):
                yield {
                    "event": "status",
                    "data": {
                        "step": "fallback",
                        "message": f"โมเดล {model_name} ล้มเหลว กำลังสลับไป {models_to_try[attempt + 1]}...",
                    },
                }
        finally:
            # บวกยอดจริงของสตรีมนี้เข้า usage เพียงครั้งเดียว (ไม่ทับยอดของ rewrite_query และยังได้ยอดแม้โดนกด Stop)
            if usage is not None and (stream_prompt_tokens or stream_completion_tokens):
                usage.add(stream_prompt_tokens, stream_completion_tokens)

    yield {"event": "error", "data": {"message": f"โมเดลทั้งหมดล้มเหลว: {last_error}"}}

def main() -> None:
    cfg = load_settings()
    llm_cfg = load_llm_settings()
    code_pattern = re.compile(cfg.code_pattern_raw)
    stopwords = build_stopwords(cfg.stopwords_keep, cfg.stopwords_extra)
    access_roles = ["public"]

    print("1) กำลังโหลดโมเดลค้นหาและเชื่อมต่อ LLM client...")
    embed_model = SentenceTransformer(cfg.embed_model)
    reranker = CrossEncoder(cfg.rerank_model)
    client = OpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key,
        timeout=llm_cfg.timeout_sec,
    )

    test_queries = [
        "ปี 2 เทอม 2 สาย AI เรียนวิชาอะไรบ้าง",
        "INT270 เรียนเกี่ยวกับอะไร และต้องเรียนวิชาอะไรก่อนหน้า",
        "ค่าเทอมหลักสูตรนี้ภาคการศึกษาละกี่บาท",  # เคสจงใจถามนอกเอกสารเพื่อเทสต์ Guardrail
        "ค่าหอพักใน มจธ. เดือนละกี่บาท",
    ]

    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        for q in test_queries:
            print(f"\n{'=' * 74}")
            print(f"คำถาม: {q}")

            t_ret = time.perf_counter()
            hits = retrieve_context(
                conn=conn,
                embed_model=embed_model,
                reranker=reranker,
                query=q,
                access_roles=access_roles,
                code_pattern=code_pattern,
                stopwords=stopwords,
                retrieval_top_k=cfg.retrieval_top_k,
                rerank_top_k=cfg.rerank_top_k,
                neighbor_window=cfg.neighbor_window,
                rrf_k=cfg.rrf_k,
                rrf_weight_vector=cfg.rrf_weight_vector,
                rrf_weight_keyword=cfg.rrf_weight_keyword,
                rrf_weight_metadata=cfg.rrf_weight_metadata,
            )
            ret_ms = (time.perf_counter() - t_ret) * 1000
            print(
                f"  [Retrieval] ดึงมาได้ {len(hits)} ก้อน "
                f"(idx={[h.chunk_index for h in hits]}) ใช้เวลา {ret_ms:.0f} ms"
            )

            res = generate_answer(client, llm_cfg, q, hits)
            fb_tag = " [FALLBACK]" if res.used_fallback else ""
            print(
                f"  [LLM] model={res.model_used}{fb_tag} | "
                f"sufficient={res.answer.is_sufficient} | "
                f"latency={res.latency_ms:.0f} ms | "
                f"tokens={res.prompt_tokens} in / {res.completion_tokens} out"
            )
            print(f"\nคำตอบ:\n{res.answer.answer}")

            if res.verified_citations:
                print("\nแหล่งอ้างอิงที่ยืนยันจาก DB:")
                for c in res.verified_citations:
                    print(f"  - [DOC {c.doc_no}] {c.filename} ({c.page_label})")
                    print(f"    อ้างข้อความ: \"{c.quote}\"")


if __name__ == "__main__":
    main()