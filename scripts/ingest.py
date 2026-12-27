from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from psycopg.types.json import Jsonb
from sentence_transformers import SentenceTransformer

from app.core.config import DOC_PROFILES, load_settings
from app.core.db import get_connection, init_schema
from app.services.chunking import chunk_document, extract_and_clean_pdf
from app.services.text_utils import clean_text, format_chunk_for_model, tokenize_thai

DEFAULT_INPUT_FILE = "2.SIT_วท.บ.เทคโนโลยีสารสนเทศ_67.pdf"

# ปิดคำเตือนยาวเกิน 512 tokens เฉพาะตอนวัดขนาดก่อนหั่นจริง
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest ไฟล์ PDF หรือ TXT เข้า PostgreSQL (pgvector + tsvector)"
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help=f"เส้นทางไฟล์ .pdf หรือ .txt (ค่าเริ่มต้น: {DEFAULT_INPUT_FILE})",
    )
    parser.add_argument(
        "--pdf",
        default=None,
        help="เส้นทางไฟล์ (รองรับคำสั่งแบบเดิม เทียบเท่าการส่ง path ตรงๆ)",
    )
    parser.add_argument(
        "--doc-type",
        default="general",
        choices=sorted(DOC_PROFILES.keys()),
        help="โปรไฟล์การแบ่งหัวข้อเอกสาร",
    )
    parser.add_argument(
        "--role",
        "--access-role",
        dest="access_role",
        default="public",
        choices=["public", "student", "staff"],
        help="สิทธิ์การเข้าถึงเอกสารสำหรับ RBAC (public, student, staff)",
    )
    parser.add_argument("--force", action="store_true", help="บังคับประมวลผลซ้ำแม้ hash ไม่เปลี่ยน")
    args = parser.parse_args()

    target_file = args.file or args.pdf or DEFAULT_INPUT_FILE
    file_path = Path(target_file)
    if not file_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์เอกสาร: {file_path}")

    cfg = load_settings()
    profile = DOC_PROFILES[args.doc_type]
    code_pattern = re.compile(cfg.code_pattern_raw)
    source_name = file_path.name
    file_hash = compute_sha256(file_path)

    print(
        f"1) เตรียม Schema และตรวจไฟล์ {source_name} "
        f"(role={args.access_role}, hash={file_hash[:12]}...)"
    )
    init_schema(cfg.db_dsn, cfg.embed_dim)

    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_hash, status, access_role FROM documents WHERE filename = %s;",
                (source_name,),
            )
            existing = cur.fetchone()

    if (
        existing
        and existing[0] == file_hash
        and existing[1] == "ready"
        and existing[2] == args.access_role
        and not args.force
    ):
        print("   ไฟล์นี้ถูก ingest ไปแล้วและเนื้อหา/สิทธิ์ไม่เปลี่ยน (ข้าม — ใส่ --force หากต้องการทำใหม่)")
        return

    if file_path.suffix.lower() == ".txt":
        print("2) อ่านข้อความ UTF-8 จากไฟล์ .txt (กำหนดเป็นหน้า 1)...")
        raw_text = file_path.read_text(encoding="utf-8")
        cleaned_text = clean_text(raw_text.replace("\r\n", "\n").replace("\r", "\n")).strip()
        cleaned_pages = [(1, cleaned_text)] if cleaned_text else []
        boilerplate_sigs: list[str] = []
        print(f"   ได้ {len(cleaned_pages)} หน้า ({len(cleaned_text)} ตัวอักษร)")
    else:
        print("2) แกะข้อความ PDF และตรวจตัด Header/Footer ซ้ำอัตโนมัติ...")
        cleaned_pages, boilerplate_sigs = extract_and_clean_pdf(
            str(file_path),
            margin_lines=cfg.header_margin_lines,
            min_pages=cfg.header_min_pages,
            repeat_ratio=cfg.header_repeat_ratio,
        )
        print(f"   ได้ {len(cleaned_pages)} หน้า | ตัดบรรทัดซ้ำอัตโนมัติ {len(boilerplate_sigs)} รูปแบบ:")
        for sig in boilerplate_sigs:
            print(f"     - {sig}")

    print(f"3) โหลดโมเดล {cfg.embed_model} และหั่นเอกสารด้วยโปรไฟล์ '{args.doc_type}'...")
    embed_model = SentenceTransformer(cfg.embed_model)
    tokenizer = embed_model.tokenizer

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])

    chunks = chunk_document(
        cleaned_pages=cleaned_pages,
        source_name=source_name,
        profile=profile,
        code_pattern=code_pattern,
        token_len=token_len,
        max_tokens=cfg.chunk_max_tokens,
        overlap_tokens=cfg.chunk_overlap_tokens,
        min_chunk_chars=cfg.min_chunk_chars,
    )
    max_body_tok = max((token_len(c.content) for c in chunks), default=0)
    print(f"   หั่นได้ {len(chunks)} chunks (ก้อนเนื้อหาใหญ่สุด {max_body_tok} tokens)")

    # เตรียมข้อมูลและสร้าง Embedding ให้เสร็จก่อนเปิด DB write transaction
    print("4) สร้าง Embeddings และข้อความตัดคำสำหรับ tsvector (นอก transaction)...")
    passage_texts = [
        f"passage: {format_chunk_for_model(source_name, c.page_start, c.page_end, c.section_title, c.content)}"
        for c in chunks
    ]
    embeddings = embed_model.encode(
        passage_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    if embeddings.shape[1] != cfg.embed_dim:
        raise ValueError(
            f"ขนาด embedding ({embeddings.shape[1]}) ไม่ตรงกับ EMBED_DIM ({cfg.embed_dim}) ใน .env"
        )

    # ใส่เฉพาะ section_title + content เข้า search_vector (ไม่ใส่คำ boilerplate อย่าง 'เอกสาร/หน้า')
    fts_texts = [
        " ".join(tokenize_thai(f"{c.section_title or ''} {c.content}", code_pattern))
        for c in chunks
    ]

    print("5) บันทึกลง PostgreSQL แบบ Atomic Transaction เดียว...")
    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (filename, doc_type, access_role, file_hash, page_count, status)
                    VALUES (%s, %s, %s, %s, %s, 'processing')
                    ON CONFLICT (filename) DO UPDATE SET
                        doc_type = EXCLUDED.doc_type,
                        access_role = EXCLUDED.access_role,
                        file_hash = EXCLUDED.file_hash,
                        page_count = EXCLUDED.page_count,
                        status = 'processing',
                        updated_at = NOW()
                    RETURNING id;
                    """,
                    (source_name, args.doc_type, args.access_role, file_hash, len(cleaned_pages)),
                )
                document_id = cur.fetchone()[0]

                cur.execute("DELETE FROM document_chunks WHERE document_id = %s;", (document_id,))

                rows = [
                    (
                        document_id,
                        c.chunk_index,
                        c.page_start,
                        c.page_end,
                        c.section_title,
                        c.content,
                        Jsonb(c.metadata),
                        vec,
                        fts,
                    )
                    for c, vec, fts in zip(chunks, embeddings, fts_texts)
                ]
                cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        document_id, chunk_index, page_start, page_end,
                        section_title, content, metadata, embedding, search_vector
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, to_tsvector('simple', %s));
                    """,
                    rows,
                )

                cur.execute(
                    "UPDATE documents SET status = 'ready', updated_at = NOW() WHERE id = %s;",
                    (document_id,),
                )

    print(f"เสร็จสมบูรณ์! บันทึก {len(chunks)} chunks (document_id={document_id})")


if __name__ == "__main__":
    main()