from __future__ import annotations
from psycopg_pool import ConnectionPool

import psycopg
from pgvector.psycopg import register_vector


def get_connection(db_dsn: str, autocommit: bool = False) -> psycopg.Connection:
    """เปิด connection และลงทะเบียน vector type adapter"""
    conn = psycopg.connect(db_dsn, autocommit=autocommit)
    register_vector(conn)
    return conn


def init_schema(db_dsn: str, embed_dim: int) -> None:
    """สร้าง extension, ตาราง documents/document_chunks และ indexes (รันซ้ำได้ปลอดภัย)
    หมายเหตุ: ในระบบจริงขนาดใหญ่มักใช้ migration tool เช่น Alembic แทน CREATE IF NOT EXISTS
    """
    with psycopg.connect(db_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    filename TEXT NOT NULL UNIQUE,
                    doc_type TEXT NOT NULL DEFAULT 'general',
                    access_role TEXT NOT NULL DEFAULT 'public',
                    file_hash TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing'
                        CHECK (status IN ('processing', 'ready', 'failed')),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)

            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    section_title TEXT,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({embed_dim}) NOT NULL,
                    search_vector tsvector NOT NULL,
                    UNIQUE (document_id, chunk_index)
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
                ON document_chunks USING GIN (search_vector);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_metadata
                ON document_chunks USING GIN (metadata);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON document_chunks USING hnsw (embedding vector_cosine_ops);
            """)

def _configure_vector_conn(conn: psycopg.Connection) -> None:
    """ลงทะเบียน pgvector อัตโนมัติให้ทุกสายเชื่อมใหม่ที่ Pool สร้างขึ้น"""
    register_vector(conn)


def create_pool(db_dsn: str, min_size: int = 1, max_size: int = 5) -> ConnectionPool:
    """สร้าง Connection Pool แบบยังไม่เปิดทันที (ไปสั่ง pool.open() ตอน FastAPI start)"""
    return ConnectionPool(
        conninfo=db_dsn,
        min_size=min_size,
        max_size=max_size,
        kwargs={"autocommit": True},
        configure=_configure_vector_conn,
        open=False,
    )