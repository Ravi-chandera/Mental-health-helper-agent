from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ai_layer.utils.app_logger import get_logger
from config import DATA_DIR

_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_log_path() -> Path:
    return Path(DATA_DIR) / "api.log.jsonl"


def _truncate_str(s: str, *, limit: int = 1200) -> str:
    if len(s) <= limit:
        return s
    return s[:limit] + f"...(truncated,{len(s)}chars)"


def _sanitize(obj: Any, *, str_limit: int = 1200, depth: int = 0, depth_limit: int = 6) -> Any:
    """
    Best-effort sanitizer so logs remain readable and safe:
    - truncates long strings
    - caps nesting depth
    - falls back to repr() for unknown types
    """
    if depth > depth_limit:
        return "(depth_limit_reached)"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return _truncate_str(obj, limit=str_limit)
    if isinstance(obj, (list, tuple)):
        return [_sanitize(x, str_limit=str_limit, depth=depth + 1, depth_limit=depth_limit) for x in obj[:200]]
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in list(obj.items())[:200]:
            out[str(k)] = _sanitize(v, str_limit=str_limit, depth=depth + 1, depth_limit=depth_limit)
        return out
    return _truncate_str(repr(obj), limit=str_limit)


def log_api_event(
    event_type: str,
    payload: Dict[str, Any],
    *,
    log_path: Optional[str | os.PathLike[str]] = None,
) -> None:
    """
    Dedicated API request/response logger (JSONL).
    Use this to learn the end-to-end flow without digging into server stdout/stderr.
    """
    try:
        path = Path(log_path) if log_path else _default_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "ts": _now_iso(),
            "type": event_type,
            "payload": _sanitize(payload),
        }

        line = json.dumps(record, ensure_ascii=False)
        with _lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        try:
            get_logger("api").info(
                "API event",
                extra={"event_type": event_type, "payload_keys": sorted(payload.keys())},
            )
        except Exception:
            pass
    except Exception:
        return


def log_api_request(
    *,
    request_id: str,
    method: str,
    path: str,
    query_params: Dict[str, Any],
    body: Any,
) -> None:
    log_api_event(
        "api.request",
        {
            "request_id": request_id,
            "method": method,
            "path": path,
            "query": query_params,
            "body": body,
        },
    )


def log_api_response(
    *,
    request_id: str,
    method: str,
    path: str,
    status_code: int,
    duration_ms: float,
) -> None:
    log_api_event(
        "api.response",
        {
            "request_id": request_id,
            "method": method,
            "path": path,
            "status_code": status_code,
            "duration_ms": round(duration_ms, 2),
        },
    )


