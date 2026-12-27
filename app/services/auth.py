from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt


JWT_ALGORITHM = "HS256"
COOKIE_NAME = "access_token"

ph = PasswordHasher()
bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class UserContext:
    user_id: str
    username: str
    role: str
    allowed_roles: list[str]


ROLE_HIERARCHY: dict[str, list[str]] = {
    "guest": ["public"],
    "student": ["public", "student"],
    "staff": ["public", "student", "staff"],
}


def _get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        return "dev-only-insecure-secret-please-set-env"
    return secret


def get_expire_minutes() -> int:
    return int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


def is_cookie_secure() -> bool:
    return os.getenv("COOKIE_SECURE", "false").strip().lower() == "true"


def authenticate_user(conn, username: str, password: str) -> UserContext | None:
    """ค้นหาผู้ใช้ในตาราง users และตรวจรหัสผ่านด้วย Argon2id"""
    row = conn.execute(
        """
        SELECT id::text, username, password_hash, role, is_active
        FROM users
        WHERE username = %s
        """,
        (username.strip(),),
    ).fetchone()

    if not row:
        return None

    user_id, db_username, password_hash, role, is_active = row
    if not is_active or role not in ROLE_HIERARCHY:
        return None

    try:
        ph.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return None

    return UserContext(
        user_id=user_id,
        username=db_username,
        role=role,
        allowed_roles=ROLE_HIERARCHY[role],
    )


def create_access_token(user: UserContext) -> str:
    now = datetime.now(timezone.utc)
    expire_at = now + timedelta(minutes=get_expire_minutes())
    payload = {
        "sub": user.user_id,
        "username": user.username,
        "role": user.role,
        "iat": now,
        "exp": expire_at,
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> UserContext:
    """
    อ่าน JWT จาก HttpOnly Cookie เป็นหลัก (fallback เป็น Authorization: Bearer)
    - ไม่มีทั้งคู่ -> สิทธิ์ guest (public)
    - มีแต่ปลอม/หมดอายุ -> เด้งออกด้วย HTTP 401
    """
    token = request.cookies.get(COOKIE_NAME)
    if not token and credentials is not None:
        token = credentials.credentials

    if not token:
        return UserContext(
            user_id="anonymous",
            username="guest",
            role="guest",
            allowed_roles=ROLE_HIERARCHY["guest"],
        )

    try:
        payload = jwt.decode(
            token,
            _get_jwt_secret(),
            algorithms=[JWT_ALGORITHM],
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="เซสชันหมดอายุแล้ว กรุณาเข้าสู่ระบบใหม่",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token ไม่ถูกต้องหรือถูกแก้ไข",
        )

    user_id = payload.get("sub")
    username = payload.get("username", "unknown")
    role = payload.get("role")
    if not user_id or role not in ROLE_HIERARCHY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="ข้อมูลสิทธิ์ใน Token ไม่ถูกต้อง",
        )

    return UserContext(
        user_id=str(user_id),
        username=str(username),
        role=role,
        allowed_roles=ROLE_HIERARCHY[role],
    )