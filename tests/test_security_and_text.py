from __future__ import annotations

import re
import unittest
from types import SimpleNamespace

from fastapi import HTTPException

from app.core.config import load_settings
from app.core.db import get_connection
from app.services.auth import (
    COOKIE_NAME,
    ROLE_HIERARCHY,
    UserContext,
    create_access_token,
    get_current_user,
)
from app.services.memory import (
    ensure_chat_tables,
    get_or_create_session,
    get_recent_messages,
    save_turn,
)
from app.services.text_utils import clean_text, extract_codes, tokenize_thai


class TestTextUtils(unittest.TestCase):
    def test_clean_text_fixes_al_to_ai_only_standalone(self) -> None:
        self.assertEqual(clean_text("สาย Al เรียนอะไร"), "สาย AI เรียนอะไร")
        self.assertEqual(clean_text("(Al), DS, DA"), "(AI), DS, DA")
        self.assertEqual(clean_text("Algorithm Always"), "Algorithm Always")

    def test_tokenize_preserves_course_codes(self) -> None:
        pattern = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,6}-?\d{2,5}(?![A-Za-z0-9])")
        tokens = tokenize_thai("วิชา INT270 และ INT-271", pattern)
        self.assertIn("int270", tokens)
        self.assertIn("int271", tokens)
        self.assertEqual(extract_codes("INT270 INT-270", pattern), ["int270"])


class TestAuthAndRbac(unittest.TestCase):
    def test_role_hierarchy(self) -> None:
        self.assertEqual(ROLE_HIERARCHY["guest"], ["public"])
        self.assertEqual(ROLE_HIERARCHY["student"], ["public", "student"])
        self.assertEqual(ROLE_HIERARCHY["staff"], ["public", "student", "staff"])

    def test_guest_without_cookie_or_header(self) -> None:
        fake_req = SimpleNamespace(cookies={})
        user = get_current_user(fake_req, credentials=None)
        self.assertEqual(user.role, "guest")
        self.assertEqual(user.allowed_roles, ["public"])

    def test_valid_and_tampered_cookie_token(self) -> None:
        staff = UserContext("u1", "staff1", "staff", ROLE_HIERARCHY["staff"])
        token = create_access_token(staff)
        decoded = get_current_user(SimpleNamespace(cookies={COOKIE_NAME: token}), None)
        self.assertEqual(decoded.user_id, "u1")
        self.assertEqual(decoded.role, "staff")

        with self.assertRaises(HTTPException) as ctx:
            get_current_user(SimpleNamespace(cookies={COOKIE_NAME: token + "tamper"}), None)
        self.assertEqual(ctx.exception.status_code, 401)


class TestSessionIdor(unittest.TestCase):
    def test_session_memory_and_idor_block(self) -> None:
        cfg = load_settings()
        with get_connection(cfg.db_dsn, autocommit=False) as conn:
            ensure_chat_tables(conn)
            sid = get_or_create_session(conn, None, "__unit_test_a__", "หัวข้อทดสอบ")
            save_turn(conn, sid, "INT270 เรียนอะไร", "เรียนคณิตศาสตร์สำหรับ AI")
            hist = get_recent_messages(conn, sid, limit=6)
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[0].role, "user")
            self.assertEqual(hist[1].role, "assistant")

            with self.assertRaises(HTTPException) as ctx:
                get_or_create_session(conn, sid, "__unit_test_b__", "")
            self.assertEqual(ctx.exception.status_code, 403)
            conn.rollback()


if __name__ == "__main__":
    unittest.main()
