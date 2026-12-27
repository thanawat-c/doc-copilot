from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.api.schemas import LoginRequest
from app.core.resources import AppResources
from app.services.auth import (
    COOKIE_NAME,
    UserContext,
    authenticate_user,
    create_access_token,
    get_current_user,
    get_expire_minutes,
    is_cookie_secure,
)

router = APIRouter(tags=["auth"])


@router.post("/login")
def login(body: LoginRequest, request: Request, response: Response) -> dict:
    """ตรวจสอบผู้ใช้กับตาราง users ใน PostgreSQL และออก JWT ผ่าน HttpOnly Cookie"""
    res: AppResources = request.app.state.res
    with res.pool.connection() as conn:
        user = authenticate_user(conn, body.username, body.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง",
        )
    token = create_access_token(user)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_cookie_secure(),
        max_age=get_expire_minutes() * 60,
        path="/",
    )
    return {
        "authenticated": True,
        "user_id": user.user_id,
        "username": user.username,
        "role": user.role,
        "allowed_roles": user.allowed_roles,
    }


@router.post("/logout")
def logout(response: Response) -> dict:
    """ล้าง HttpOnly Cookie เพื่อออกจากระบบ"""
    response.delete_cookie(key=COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def me(user: UserContext = Depends(get_current_user)) -> dict:
    """คืนสถานะผู้ใช้ปัจจุบันจาก HttpOnly Cookie (หรือ guest หากยังไม่ล็อกอิน)"""
    return {
        "authenticated": user.role != "guest",
        "user_id": user.user_id,
        "username": user.username,
        "role": user.role,
        "allowed_roles": user.allowed_roles,
    }
