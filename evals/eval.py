from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from openai import OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.config import LLMSettings, load_llm_settings, load_settings
from app.core.db import get_connection
from app.services.rag import build_context_block, generate_answer, rewrite_query
from app.services.retrieval import ChunkHit, retrieve_context
from app.services.text_utils import build_stopwords


# --- LLM-as-a-Judge Schema ---
class JudgeScore(BaseModel):
    faithfulness: int = Field(
        ge=1,
        le=5,
        description="1-5: คำตอบอิงจาก <context> เท่านั้น ไม่แต่งเติมหรือมโนข้อมูลนอกเอกสาร (5 = ตรงเอกสารทั้งหมด)",
    )
    correctness: int = Field(
        ge=1,
        le=5,
        description="1-5: คำตอบตอบตรงคำถาม ครบถ้วน และสอดคล้องกับ <context> (5 = ครบถ้วนแม่นยำ)",
    )
    reason: str = Field(description="เหตุผลสั้นๆ 1 ประโยคภาษาไทย")


JUDGE_SYSTEM_PROMPT = """คุณคือผู้ประเมินคุณภาพระบบ RAG (RAG Evaluator)
จงให้คะแนนคำตอบของระบบโดยเทียบกับ <context> และคำถามของผู้ใช้ตามเกณฑ์ต่อไปนี้:
- faithfulness (1-5): ตรวจสอบว่าคำตอบมีข้อมูลมโนนอกเหนือจาก <context> หรือไม่ (5 = ไม่มีข้อมูลมโนเลย)
- correctness (1-5): ตรวจสอบว่าคำตอบครบถ้วนและตอบตรงคำถามหรือไม่ (5 = ครบถ้วนแม่นยำ)
  หมายเหตุ: หากคำถามไม่มีข้อมูลใน <context> และระบบปฏิเสธว่าไม่พบข้อมูลอย่างถูกต้อง ให้คะแนน faithfulness=5 และ correctness=5"""


def _hit_overlaps_pages(hit: ChunkHit, expected_pages: list[int]) -> bool:
    if not expected_pages:
        return False
    hit_pages = set(range(hit.page_start, hit.page_end + 1))
    return bool(hit_pages.intersection(expected_pages))


def _retrieval_metrics(
    hits: list[ChunkHit],
    expected_pages: list[int],
    expected_keywords: list[str],
) -> dict[str, Any]:
    """คำนวณ Page Hit Rate, MRR และ Context Keyword Recall จากก้อนที่ดึงมาได้"""
    first_hit_rank: int | None = None
    for rank, h in enumerate(hits, start=1):
        if _hit_overlaps_pages(h, expected_pages):
            first_hit_rank = rank
            break

    page_hit = first_hit_rank is not None
    mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    combined_text = "\n".join(f"{h.section_title or ''} {h.content}" for h in hits).lower()
    missing_kw = [kw for kw in expected_keywords if kw.lower() not in combined_text]
    ctx_recall = (
        (len(expected_keywords) - len(missing_kw)) / len(expected_keywords)
        if expected_keywords
        else 1.0
    )

    return {
        "page_hit": page_hit,
        "first_hit_rank": first_hit_rank,
        "mrr": round(mrr, 3),
        "context_keyword_recall": round(ctx_recall, 3),
        "missing_context_keywords": missing_kw,
    }


def _keyword_recall(text: str, keywords: list[str]) -> tuple[float, list[str]]:
    if not keywords:
        return 1.0, []
    low = text.lower()
    missing = [kw for kw in keywords if kw.lower() not in low]
    return round((len(keywords) - len(missing)) / len(keywords), 3), missing


def run_llm_judge(
    client: OpenAI,
    llm_cfg: LLMSettings,
    query: str,
    hits: list[ChunkHit],
    answer_text: str,
) -> JudgeScore | None:
    context_block = build_context_block(hits) if hits else "(ไม่มีเอกสาร)"
    user_msg = (
        f"<context>\n{context_block}\n</context>\n\n"
        f"คำถาม: {query}\n\n"
        f"คำตอบของระบบ:\n{answer_text}"
    )
    for attempt in range(2):
        try:
            completion = client.beta.chat.completions.parse(
                model=llm_cfg.primary_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                response_format=JudgeScore,
            )
            return completion.choices[0].message.parsed
        except Exception as err:
            if "429" in str(err) and attempt == 0:
                print("    [!] Judge ติด 429 -> รอ 8 วินาทีแล้วลองใหม่...")
                time.sleep(8.0)
                continue
            print(f"    [!] LLM Judge ล้มเหลว ({type(err).__name__}: {err})")
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description="รันชุดทดสอบ Evals วัดคุณภาพระบบ DocCopilot RAG")
    default_dataset = str(Path(__file__).parent / "eval_dataset.json")
    default_output = str(Path(__file__).parent / "results" / "eval_results.json")
    parser.add_argument("--dataset", default=default_dataset, help="ไฟล์ชุดข้อสอบ JSON")
    parser.add_argument("--output", default=default_output, help="ไฟล์บันทึกผลลัพธ์ละเอียด")
    parser.add_argument("--retrieval-only", action="store_true", help="วัดเฉพาะด่านค้นหา (ไม่ยิง LLM ตอบ)")
    parser.add_argument("--no-rewrite", action="store_true", help="ปิด Query Rewriting เพื่อเทียบผล")
    parser.add_argument("--judge", action="store_true", help="เปิด LLM-as-a-Judge ตรวจ Faithfulness/Correctness")
    parser.add_argument("--sleep", type=float, default=1.0, help="หน่วงเวลาระหว่างเคส (วินาที) กัน Rate Limit")
    args = parser.parse_args()

    cases: list[dict[str, Any]] = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cfg = load_settings()
    llm_cfg = load_llm_settings()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Eval] โหลดโมเดลบน {device} | จำนวนข้อสอบ {len(cases)} ข้อ")
    embed_model = SentenceTransformer(cfg.embed_model, device=device)
    reranker = CrossEncoder(cfg.rerank_model, device=device, max_length=512)
    if device == "mps":
        reranker.model.half()

    client = OpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key,
        timeout=llm_cfg.timeout_sec,
    )
    code_pattern = re.compile(cfg.code_pattern_raw)
    stopwords = build_stopwords(cfg.stopwords_keep, cfg.stopwords_extra)
    access_roles = ["public"]

    results: list[dict[str, Any]] = []

    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        for i, case in enumerate(cases, start=1):
            cid = case["id"]
            query = case["query"]
            expect_suf = case["expect_sufficient"]
            exp_pages = case["expected_pages"]
            exp_kw = case["expected_keywords"]

            print(f"\n[{i}/{len(cases)}] {cid} | {query}")

            # 1) Query Rewriting
            if args.no_rewrite or args.retrieval_only:
                search_query, was_rewritten = query, False
            else:
                search_query, was_rewritten = rewrite_query(client, llm_cfg, query)

            # 2) Retrieval
            t_ret = time.perf_counter()
            hits = retrieve_context(
                conn=conn,
                embed_model=embed_model,
                reranker=reranker,
                query=search_query,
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
            ret_ms = round((time.perf_counter() - t_ret) * 1000, 1)

            row: dict[str, Any] = {
                "id": cid,
                "category": case["category"],
                "query": query,
                "search_query": search_query,
                "was_rewritten": was_rewritten,
                "expect_sufficient": expect_suf,
                "retrieval_ms": ret_ms,
                "retrieved_pages": [f"{h.page_start}-{h.page_end}" for h in hits],
            }

            if expect_suf:
                rm = _retrieval_metrics(hits, exp_pages, exp_kw)
                row.update(rm)
                print(
                    f"  Retrieval: hit={rm['page_hit']} | MRR={rm['mrr']} | "
                    f"ctx_kw={rm['context_keyword_recall']} | {ret_ms} ms"
                )
                if rm["missing_context_keywords"]:
                    print(f"    [!] ขาดคำสำคัญใน Context: {rm['missing_context_keywords']}")
            else:
                print(f"  Retrieval: (เคส Guardrail) ดึงมา {len(hits)} ก้อน | {ret_ms} ms")

            # 3) Generation + Guardrail + Citation Check
            if not args.retrieval_only:
                gen = generate_answer(client, llm_cfg, query, hits)
                actual_suf = gen.answer.is_sufficient

                # ตรวจ Guardrail: คำถามที่มีคำตอบต้อง sufficient=True, นอกเอกสารต้อง False + ไม่มี citation
                guardrail_pass = (actual_suf == expect_suf) and (
                    True if expect_suf else len(gen.verified_citations) == 0
                )

                ans_recall, missing_ans_kw = _keyword_recall(gen.answer.answer, exp_kw)

                # ตรวจว่าเลขหน้าใน verified_citations ตรงกับหน้าเฉลยจริงไหม
                citation_page_ok: bool | None = None
                if expect_suf:
                    cited_hits = [hits[c.doc_no - 1] for c in gen.verified_citations]
                    citation_page_ok = any(
                        _hit_overlaps_pages(h, exp_pages) for h in cited_hits
                    )

                row.update(
                    {
                        "llm_ms": round(gen.latency_ms, 1),
                        "model_used": gen.model_used,
                        "used_fallback": gen.used_fallback,
                        "actual_sufficient": actual_suf,
                        "guardrail_pass": guardrail_pass,
                        "citation_page_ok": citation_page_ok,
                        "answer_keyword_recall": ans_recall if expect_suf else None,
                        "missing_answer_keywords": missing_ans_kw if expect_suf else [],
                        "answer": gen.answer.answer,
                        "citations": [
                            {"doc_no": c.doc_no, "page": c.page_label}
                            for c in gen.verified_citations
                        ],
                    }
                )

                print(
                    f"  LLM: guardrail={'PASS' if guardrail_pass else 'FAIL'} | "
                    f"cite_ok={citation_page_ok} | ans_kw={ans_recall if expect_suf else '-'} | "
                    f"{gen.latency_ms:.0f} ms"
                )
                if expect_suf and missing_ans_kw:
                    print(f"    [!] ขาดคำสำคัญในคำตอบ: {missing_ans_kw}")

                # 4) LLM-as-a-Judge (ถ้าเปิด --judge)
                if args.judge:
                    score = run_llm_judge(client, llm_cfg, query, hits, gen.answer.answer)
                    if score:
                        row["judge"] = score.model_dump()
                        print(
                            f"  Judge: faith={score.faithfulness}/5 | "
                            f"correct={score.correctness}/5 | {score.reason}"
                        )

                if args.sleep > 0 and i < len(cases):
                    time.sleep(args.sleep)

            results.append(row)

    # --- สรุปคะแนนรวม (Scorecard) ---
    answerable = [r for r in results if r["expect_sufficient"]]
    avg_ret_ms = sum(r["retrieval_ms"] for r in results) / len(results)
    hit_rate = sum(1 for r in answerable if r["page_hit"]) / len(answerable)
    avg_mrr = sum(r["mrr"] for r in answerable) / len(answerable)
    avg_ctx_kw = sum(r["context_keyword_recall"] for r in answerable) / len(answerable)

    summary: dict[str, Any] = {
        "total_cases": len(results),
        "answerable_cases": len(answerable),
        "guardrail_cases": len(results) - len(answerable),
        "retrieval_page_hit_rate": round(hit_rate, 3),
        "retrieval_mrr": round(avg_mrr, 3),
        "context_keyword_recall": round(avg_ctx_kw, 3),
        "avg_retrieval_ms": round(avg_ret_ms, 1),
    }

    if not args.retrieval_only:
        guard_rate = sum(1 for r in results if r["guardrail_pass"]) / len(results)
        cite_rate = sum(1 for r in answerable if r["citation_page_ok"]) / len(answerable)
        avg_ans_kw = sum(r["answer_keyword_recall"] for r in answerable) / len(answerable)
        avg_llm_ms = sum(r["llm_ms"] for r in results) / len(results)
        summary.update(
            {
                "guardrail_accuracy": round(guard_rate, 3),
                "citation_page_accuracy": round(cite_rate, 3),
                "answer_keyword_recall": round(avg_ans_kw, 3),
                "avg_llm_ms": round(avg_llm_ms, 1),
            }
        )
        judged = [r["judge"] for r in results if "judge" in r]
        if judged:
            summary["avg_faithfulness"] = round(
                sum(j["faithfulness"] for j in judged) / len(judged), 2
            )
            summary["avg_correctness"] = round(
                sum(j["correctness"] for j in judged) / len(judged), 2
            )

    print("\n" + "=" * 68)
    print("SCORECARD สรุปผล Evals")
    print("=" * 68)
    for k, v in summary.items():
        print(f"  {k:<28}: {v}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nบันทึกรายละเอียดทั้งหมดไว้ที่ {args.output} แล้ว")


if __name__ == "__main__":
    main()