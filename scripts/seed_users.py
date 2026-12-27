from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from argon2 import PasswordHasher
from app.core.config import load_settings
from app.core.db import get_connection


ph = PasswordHasher()

CREATE_USERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('student', 'staff')),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

UPSERT_USER_SQL = """
INSERT INTO users (username, password_hash, role)
VALUES (%s, %s, %s)
ON CONFLICT (username) DO UPDATE
SET password_hash = EXCLUDED.password_hash,
    role = EXCLUDED.role,
    is_active = TRUE;
"""


def main() -> None:
    cfg = load_settings()
    seed_accounts = [
        ("student1", "stu1234", "student"),
        ("staff1", "staff1234", "staff"),
    ]

    with get_connection(cfg.db_dsn, autocommit=True) as conn:
        conn.execute(CREATE_USERS_TABLE_SQL)
        for username, plain_password, role in seed_accounts:
            pw_hash = ph.hash(plain_password)
            conn.execute(UPSERT_USER_SQL, (username, pw_hash, role))

        rows = conn.execute(
            "SELECT username, role, LEFT(password_hash, 38) FROM users ORDER BY username"
        ).fetchall()
        print("สร้างตาราง users และบัญชีเริ่มต้นเรียบร้อย:")
        for r in rows:
            print(" ", r)


if __name__ == "__main__":
    main()