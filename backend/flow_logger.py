from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ai_layer.utils.app_logger import get_logger
from config import DATA_DIR

_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_log_path() -> Path:
    # Keep logs alongside DBs so it's easy to find on any machine.
    return Path(DATA_DIR) / "flow.log.jsonl"


def log_event(
    event_type: str,
    payload: Dict[str, Any],
    *,
    log_path: Optional[str | os.PathLike[str]] = None,
) -> None:
    """
    Append a single JSONL line describing the runtime flow.

    This is intentionally "dumb and durable":
    - JSONL so it's easy to `tail -f` and parse
    - best-effort (never raise)
    - thread-safe for FastAPI concurrency
    """
    try:
        path = Path(log_path) if log_path else _default_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "ts": _now_iso(),
            "type": event_type,
            "payload": payload,
        }

        line = json.dumps(record, ensure_ascii=False)
        with _lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        try:
            get_logger("flow").info(
                "Flow event",
                extra={
                    "event_type": event_type,
                    "payload_keys": sorted(payload.keys()),
                },
            )
        except Exception:
            # Logging must never break the app.
            pass
    except Exception:
        # Never break the app due to logging.
        return


