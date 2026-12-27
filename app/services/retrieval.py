from __future__ import annotations
import torch
import re
from dataclasses import dataclass
from typing import Any

import psycopg
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.config import load_settings
from app.core.db import get_connection
from app.services.text_utils import (
    build_query_tokens,
    build_stopwords,
    build_tsquery,
    extract_codes,
    format_chunk_for_model,
)


@dataclass(frozen=True)
class ChunkHit:
    id: Any
    document_id: Any
    filename: str
    chunk_index: int
    page_start: int
    page_end: int
    section_title: str | None
    content: str
    metadata: dict
    score: float


def _row_to_hit(row: tuple) -> ChunkHit:
    return ChunkHit(
        id=row[0],
        document_id=row[1],
        filename=row[2],
        chunk_index=row[3],
        page_start=row[4],
        page_end=row[5],
        section_title=row[6],
        content=row[7],
        metadata=row[8] or {},
        score=float(row[9]),
    )


def vector_search(
    conn: psycopg.Connection,
    embed_model: SentenceTransformer,
    query: str,
    access_roles: list[str],
    top_k: int,
) -> list[ChunkHit]:
    query_vec = embed_model.encode(f"query: {query}", normalize_embeddings=True)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_start, c.page_end,
                   c.section_title, c.content, c.metadata,
                   1 - (c.embedding <=> %s) AS score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'ready'
              AND d.access_role = ANY(%s)
            ORDER BY c.embedding <=> %s
            LIMIT %s;
            """,
            (query_vec, access_roles, query_vec, top_k),
        )
        return [_row_to_hit(row) for row in cur.fetchall()]


def keyword_search(
    conn: psycopg.Connection,
    query_tokens: list[str],
    access_roles: list[str],
    top_k: int,
) -> list[ChunkHit]:
    """Full-Text Search ด้วย tsvector + GIN (หมายเหตุ: ts_rank ของ Postgres ไม่มี IDF แบบ BM25)"""
    tsquery_str = build_tsquery(query_tokens)
    if not tsquery_str:
        return []
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH q AS (
                SELECT to_tsquery('simple', %s) AS query
            )
            SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_start, c.page_end,
                   c.section_title, c.content, c.metadata,
                   ts_rank(c.search_vector, q.query, 1) AS score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            CROSS JOIN q
            WHERE d.status = 'ready'
              AND d.access_role = ANY(%s)
              AND c.search_vector @@ q.query
            ORDER BY score DESC
            LIMIT %s;
            """,
            (tsquery_str, access_roles, top_k),
        )
        return [_row_to_hit(row) for row in cur.fetchall()]


def exact_metadata_search(
    conn: psycopg.Connection,
    query_codes: list[str],
    access_roles: list[str],
    top_k: int,
) -> list[ChunkHit]:
    """ดึงก้อนที่เป็นเจ้าของรหัสตรงตัวจาก metadata JSONB (ไม่ปนก้อนที่แค่อ้างถึงเป็น prerequisite)"""
    if not query_codes:
        return []
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_start, c.page_end,
                   c.section_title, c.content, c.metadata,
                   1.0 AS score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'ready'
              AND d.access_role = ANY(%s)
              AND c.metadata->>'primary_code' = ANY(%s)
            ORDER BY c.chunk_index
            LIMIT %s;
            """,
            (access_roles, query_codes, top_k),
        )
        return [_row_to_hit(row) for row in cur.fetchall()]


def weighted_rrf(
    streams: list[tuple[list[ChunkHit], float]],
    k: int,
    top_n: int,
) -> list[ChunkHit]:
    scores: dict[Any, float] = {}
    by_id: dict[Any, ChunkHit] = {}

    for hits, weight in streams:
        if weight <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + weight / (k + rank)
            by_id.setdefault(hit.id, hit)

    ranked_ids = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [
        ChunkHit(**{**by_id[doc_id].__dict__, "score": fused_score})
        for doc_id, fused_score in ranked_ids
    ]


def rerank(
    reranker: CrossEncoder,
    query: str,
    candidates: list[ChunkHit],
    top_k: int,
) -> list[ChunkHit]:
    if not candidates:
        return []
    # ส่งเข้า Reranker เฉพาะ Top 10 จากคะแนน RRF (ลดภาระ Cross-Encoder ลงครึ่งหนึ่ง)
    rerank_pool = candidates[:10]
    pairs = [
        (
            query,
            format_chunk_for_model(
                c.filename, c.page_start, c.page_end, c.section_title, c.content
            ),
        )
        for c in rerank_pool
    ]
    raw_scores = reranker.predict(pairs, batch_size=8)

    # คืนหน่วยความจำแคชบน Apple Silicon กันอาการช้าลงเมื่อรันหลายคำถามติดกัน
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    ranked = sorted(zip(rerank_pool, raw_scores), key=lambda x: float(x[1]), reverse=True)
    return [
        ChunkHit(**{**hit.__dict__, "score": float(score)})
        for hit, score in ranked[:top_k]
    ]


def fetch_neighbors(
    conn: psycopg.Connection,
    hit: ChunkHit,
    window: int,
) -> list[ChunkHit]:
    """ขยายก้อนก่อน-หลังเฉพาะที่อยู่ในหัวข้อและรหัสเจ้าของเดียวกัน (Same-Section Expansion)"""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_start, c.page_end,
                   c.section_title, c.content, c.metadata,
                   0.0 AS score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.document_id = %s
              AND c.chunk_index BETWEEN %s AND %s
              AND c.section_title IS NOT DISTINCT FROM %s
              AND (c.metadata->>'primary_code') IS NOT DISTINCT FROM %s
            ORDER BY c.chunk_index;
            """,
            (
                hit.document_id,
                max(0, hit.chunk_index - window),
                hit.chunk_index + window,
                hit.section_title,
                hit.metadata.get("primary_code"),
            ),
        )
        return [_row_to_hit(row) for row in cur.fetchall()]

def retrieve_context(
    conn: psycopg.Connection,
    embed_model: SentenceTransformer,
    reranker: CrossEncoder,
    query: str,
    access_roles: list[str],
    code_pattern: re.Pattern[str],
    stopwords: frozenset[str],
    retrieval_top_k: int,
    rerank_top_k: int,
    neighbor_window: int,
    rrf_k: int,
    rrf_weight_vector: float,
    rrf_weight_keyword: float,
    rrf_weight_metadata: float,
) -> list[ChunkHit]:
    """ท่อค้นหาครบชุดสำหรับส่งต่อให้ LLM: Hybrid 3 ทาง -> Weighted RRF -> Rerank -> ขยายในหัวข้อเดียวกัน"""
    query_tokens = build_query_tokens(query, code_pattern, stopwords)
    query_codes = extract_codes(query, code_pattern)

    vec_hits = vector_search(conn, embed_model, query, access_roles, retrieval_top_k)
    kw_hits = keyword_search(conn, query_tokens, access_roles, retrieval_top_k)
    meta_hits = exact_metadata_search(conn, query_codes, access_roles, retrieval_top_k)

    fused = weighted_rrf(
        [
            (vec_hits, rrf_weight_vector),
            (kw_hits, rrf_weight_keyword),
            (meta_hits, rrf_weight_metadata),
        ],
        k=rrf_k,
        top_n=retrieval_top_k,
    )
    reranked = rerank(reranker, query, fused, rerank_top_k)

    # ขยายก้อนข้างเคียงเฉพาะหัวข้อเดียวกัน และกันไม่ให้ส่งก้อนซ้ำให้ LLM
    expanded: list[ChunkHit] = []
    seen_ids: set[Any] = set()
    for hit in reranked:
        neighbors = fetch_neighbors(conn, hit, neighbor_window)
        for n in neighbors:
            if n.id not in seen_ids:
                seen_ids.add(n.id)
                expanded.append(n)
    return expanded

def check_coverage(hits: list[ChunkHit], must_contain: list[str]) -> str:
    """ตรวจจริงว่าข้อความคำตอบที่ต้องการอยู่ใน context หรือไม่ (แก้ false positive จากการเช็กแค่เลขหน้า)"""
    combined = "\n".join(f"{h.section_title or ''}\n{h.content}" for h in hits).lower()
    missing = [term for term in must_contain if term.lower() not in combined]
    if not missing:
        return f"ครบ {len(must_contain)}/{len(must_contain)}"
    return f"ขาด {len(missing)}/{len(must_contain)} ({', '.join(missing)})"


def _page_label(hit: ChunkHit) -> str:
    return f"หน้า {hit.page_start}" if hit.page_start == hit.page_end else f"หน้า {hit.page_start}-{hit.page_end}"


def show(title: str, hits: list[ChunkHit]) -> None:
    print(f"  {title}")
    if not hits:
        print("    (ไม่พบผลลัพธ์)")
        return
    for h in hits:
        preview = h.content.replace("\n", " ")[:120]
        owner = h.metadata.get("primary_code", "-")
        print(
            f"    [{h.score:>7.4f}] idx={h.chunk_index:<3} | {_page_label(h):<10} "
            f"| owner={owner:<6} | {h.section_title or '-'}"
        )
        print(f"              {preview}...")


def main() -> None:
    cfg = load_settings()
    code_pattern = re.compile(cfg.code_pattern_raw)
    stopwords = build_stopwords(cfg.stopwords_keep, cfg.stopwords_extra)
    access_roles = ["public"]

    print("1) กำลังโหลดโมเดล Embedding และ Reranker...")
    embed_model = SentenceTransformer(cfg.embed_model)
    reranker = CrossEncoder(cfg.rerank_model)
    if device == "mps":
        reranker.model.half()

    test_cases = [
        ("ปี 2 เทอม 2 สาย AI เรียนวิชาอะไรบ้าง", ["ปีที่ 2 / ภาคการศึกษาที่ 2", "INT270", "INT185"]),
        ("INT270 เรียนเกี่ยวกับอะไร", ["INT270", "พีชคณิตเชิงเส้น"]),
        ("จบสาขานี้ทำงานสายไหนได้บ้าง", ["AI Developer", "Data Scientist", "DevOps Engineer"]),
    ]

    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        for query, must_contain in test_cases:
            query_tokens = build_query_tokens(query, code_pattern, stopwords)
            query_codes = extract_codes(query, code_pattern)

            print(f"\n{'=' * 74}")
            print(f"คำถาม: {query}")
            print(f"  tsquery: {build_tsquery(query_tokens) or '(ว่าง)'} | codes: {query_codes}")

            vec_hits = vector_search(conn, embed_model, query, access_roles, cfg.retrieval_top_k)
            kw_hits = keyword_search(conn, query_tokens, access_roles, cfg.retrieval_top_k)
            meta_hits = exact_metadata_search(conn, query_codes, access_roles, cfg.retrieval_top_k)

            fused = weighted_rrf(
                [
                    (vec_hits, cfg.rrf_weight_vector),
                    (kw_hits, cfg.rrf_weight_keyword),
                    (meta_hits, cfg.rrf_weight_metadata),
                ],
                k=cfg.rrf_k,
                top_n=cfg.retrieval_top_k,
            )
            reranked = rerank(reranker, query, fused, cfg.rerank_top_k)

            print(
                f"  [เช็กเนื้อหาคำตอบจริง] "
                f"Vector20: {check_coverage(vec_hits, must_contain)} | "
                f"Keyword20: {check_coverage(kw_hits, must_contain)} | "
                f"Meta: {check_coverage(meta_hits, must_contain)} | "
                f"Rerank{cfg.rerank_top_k}: {check_coverage(reranked, must_contain)}"
            )

            show("1) Vector Only (Top 3):", vec_hits[:3])
            show("2) Keyword Only / tsvector (Top 3):", kw_hits[:3])
            show("3) Exact Metadata Owner:", meta_hits[:3])
            show("4) Hybrid (Weighted RRF) + Reranker (Top 3):", reranked)

            if reranked:
                neighbors = fetch_neighbors(conn, reranked[0], cfg.neighbor_window)
                print(
                    f"  [หลังขยาย ±{cfg.neighbor_window} รอบอันดับ 1] "
                    f"เช็กเนื้อหาคำตอบจริง: {check_coverage(neighbors, must_contain)}"
                )
                print(f"  >> ข้อมูลอันดับ 1 แบบขยาย (idx {[n.chunk_index for n in neighbors]}):")
                for n in neighbors:
                    tag = "อันดับ 1 ★" if n.id == reranked[0].id else "ข้างเคียง"
                    print(f"     [{tag}] idx={n.chunk_index} | {_page_label(n)} | {n.section_title or '-'}")
                    print(f"     {n.content[:260]}{'...' if len(n.content) > 260 else ''}")


if __name__ == "__main__":
    main()