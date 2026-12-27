from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import sys
from typing import Any


# กระเป๋าเสื้อส่วนตัวของแต่ละ async request (ไม่ตีกันแม้คนยิงพร้อมกัน)
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    """แปลง Log Record เป็น JSON 1 บรรทัด พร้อมแปะ request_id อัตโนมัติ"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            "request_id": request_id_ctx.get(),
        }

        # ดึงฟิลด์เสริมที่ส่งมาผ่าน log_event(...)
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """ตั้งค่า Logger หลักของแอป (เรียก 1 ครั้งใน app/main.py)"""
    logger = logging.getLogger("doc_copilot")
    logger.setLevel(level.upper())
    logger.propagate = False  # ไม่ส่งซ้ำขึ้น root logger ของ uvicorn

    # ล้าง handler เดิมกัน Log ออกเบิ้ลตอน uvicorn --reload
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("doc_copilot")


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """ฟังก์ชันช่วยพ่น Structured Log แบบสั้นและอ่านง่าย"""
    get_logger().log(level, event, extra={"fields": fields})