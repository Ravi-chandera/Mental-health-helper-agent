from __future__ import annotations

import logging
import os
import sys
import threading
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple


# Resolve project root relative to this file so imports work regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_BASE = Path(os.getenv("APP_LOG_DIR", PROJECT_ROOT / "logs"))


@dataclass
class RunContext:
    run_id: str
    question_id: str
    logger_name: str
    log_path: Path


_run_ctx: ContextVar[Optional[RunContext]] = ContextVar("run_ctx", default=None)
_base_logger: Optional[logging.Logger] = None

# Global registry of active run contexts by chat_id for cross-thread access.
# This is needed because ContextVars don't propagate to thread pool executors
# used by LangGraph.
_active_runs: Dict[str, RunContext] = {}
_active_runs_lock = threading.Lock()


def _should_log_to_stdout() -> bool:
    """Return True if stdout logging is explicitly enabled."""
    return os.getenv("APP_LOG_STDOUT", "0").strip().lower() not in {"0", "false", "no", "off", ""}


def _ensure_base_logger() -> logging.Logger:
    """
    Create a root application logger that always emits to stdout.

    Individual runs attach their own file handlers; this base logger ensures that
    ad-hoc logs still surface somewhere sensible.
    """
    global _base_logger
    if _base_logger:
        return _base_logger

    logger = logging.getLogger("cbt_app")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        if _should_log_to_stdout():
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logger.addHandler(console_handler)
        else:
            # Avoid "No handlers could be found" warnings while keeping stdout clean.
            logger.addHandler(logging.NullHandler())

    _base_logger = logger
    return logger


class _RunContextFilter(logging.Filter):
    """Inject run/question context into every log record."""

    def __init__(self, run_id: str, question_id: str) -> None:
        self.run_id = run_id
        self.question_id = question_id

    def filter(self, record: logging.LogRecord) -> bool:  # pragma: no cover - trivial
        record.run_id = self.run_id
        record.question_id = self.question_id
        return True


def _slugify(label: str, *, max_length: int = 60) -> str:
    cleaned = []
    for ch in label.strip().lower():
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("-")
    slug = "".join(cleaned).strip("-") or "question"
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug[:max_length]


def _build_log_path(chat_id: str) -> Path:
    """Build log path using only chat_id to ensure one log file per chat session."""
    day_dir = DEFAULT_LOG_BASE / datetime.now().strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    safe_chat_id = _slugify(chat_id)
    return day_dir / f"{safe_chat_id}.log"


def start_run_logger(
    *,
    question_id: str,
    chat_id: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Tuple[logging.Logger, Path]:
    """
    Create a run-scoped logger that writes to logs/<YYYY-MM-DD>/<chat_id>.log
    and also mirrors to stdout.
    
    Uses chat_id as the stable identifier so all logs for a chat (including
    resumes) go to the same file.
    """
    base_logger = _ensure_base_logger()

    # Use chat_id as the primary identifier for consistent log files
    resolved_chat_id = chat_id or question_id or f"run-{uuid.uuid4().hex[:8]}"
    resolved_run_id = run_id or resolved_chat_id
    resolved_question = question_id or resolved_chat_id
    
    # Check if we already have an active run for this chat_id (resume case)
    with _active_runs_lock:
        existing_ctx = _active_runs.get(resolved_chat_id)
        if existing_ctx:
            # Reuse existing logger and log file
            _run_ctx.set(existing_ctx)
            logger = logging.getLogger(existing_ctx.logger_name)
            logger.info(
                "Resumed existing run logger",
                extra={
                    "run_id": existing_ctx.run_id,
                    "question_id": existing_ctx.question_id,
                    "log_path": str(existing_ctx.log_path),
                },
            )
            return logger, existing_ctx.log_path
    
    # Build log path using only chat_id to avoid duplicate names
    log_path = _build_log_path(resolved_chat_id)

    # Use chat_id for logger name to ensure consistency across requests
    logger_name = f"cbt_app.{resolved_chat_id}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    # Set propagate=True so child loggers (e.g., agents) propagate to this logger's handlers
    logger.propagate = True

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] [%(name)s] [run:%(run_id)s question:%(question_id)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        context_filter = _RunContextFilter(resolved_run_id, resolved_question)

        # Use append mode so resumes add to the same file
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(context_filter)

        logger.addHandler(file_handler)
        if _should_log_to_stdout():
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            console_handler.addFilter(context_filter)
            logger.addHandler(console_handler)

    ctx = RunContext(
        run_id=resolved_run_id,
        question_id=resolved_question,
        logger_name=logger_name,
        log_path=log_path,
    )
    _run_ctx.set(ctx)
    
    # Register in global active runs for cross-thread access
    with _active_runs_lock:
        _active_runs[resolved_chat_id] = ctx

    base_logger.info(
        "Initialized run logger",
        extra={
            "run_id": resolved_run_id,
            "question_id": resolved_question,
            "log_path": str(log_path),
        },
    )

    return logger, log_path


def end_run_logger(run_id: Optional[str] = None, *, chat_id: Optional[str] = None) -> None:
    """
    Remove handlers for the current run logger to avoid descriptor leaks.
    
    NOTE: We don't close handlers immediately since the chat may be resumed.
    We just clear the context. Handlers will be cleaned up when the logger
    is garbage collected or when the process ends.
    """
    ctx = _run_ctx.get()
    if not ctx:
        return

    if run_id and ctx.run_id != run_id:
        return

    # Don't close handlers - keep them for potential resume
    # Just clear the context
    _run_ctx.set(None)
    
    # Note: We intentionally don't remove from _active_runs here
    # because the chat may be resumed. The entry will be overwritten
    # on next start_run_logger call for the same chat_id.


def get_logger(name: str = "app", *, chat_id: Optional[str] = None) -> logging.Logger:
    """
    Get a logger bound to the current run context, or fall back to the base logger.
    
    This function handles the case where agents run in thread pools (LangGraph)
    where ContextVars don't propagate. It uses a global registry of active runs
    as a fallback.
    
    Args:
        name: Logger name suffix (e.g., "api.chat" or module __name__)
        chat_id: Optional chat_id to look up the run context directly
    """
    # First, try the ContextVar (works in the main async context)
    ctx = _run_ctx.get()
    if ctx:
        return logging.getLogger(f"{ctx.logger_name}.{name}")
    
    # If chat_id is provided, look it up directly
    if chat_id:
        with _active_runs_lock:
            ctx = _active_runs.get(chat_id)
            if ctx:
                return logging.getLogger(f"{ctx.logger_name}.{name}")
    
    # Fallback: if there's exactly one active run, use it
    # This handles the common case where only one chat is being processed
    with _active_runs_lock:
        if len(_active_runs) == 1:
            ctx = next(iter(_active_runs.values()))
            return logging.getLogger(f"{ctx.logger_name}.{name}")
        
        # If multiple runs exist but chat_id wasn't provided or didn't match,
        # try to find a match by checking if any run's question_id matches
        if chat_id and len(_active_runs) > 1:
            for active_chat_id, active_ctx in _active_runs.items():
                if active_ctx.question_id == chat_id or active_chat_id == chat_id:
                    return logging.getLogger(f"{active_ctx.logger_name}.{name}")

    # Last resort: fall back to base logger (but warn if we had a chat_id)
    base_logger = _ensure_base_logger()
    if chat_id:
        # Log a warning to base logger (won't go to file, but helps debug)
        base_logger.warning(
            f"Could not find run logger for chat_id={chat_id}, "
            f"using base logger for {name}. Active runs: {list(_active_runs.keys())}"
        )
    return base_logger.getChild(name)


def current_log_path() -> Optional[Path]:
    ctx = _run_ctx.get()
    if ctx:
        return ctx.log_path
    # Fallback to active runs
    with _active_runs_lock:
        if len(_active_runs) == 1:
            return next(iter(_active_runs.values())).log_path
    return None


def set_current_chat_id(chat_id: str) -> None:
    """
    Set the current chat_id for logging in contexts where ContextVar doesn't propagate.
    
    This is useful for LangGraph agents that run in thread pools. Call this at the
    start of agent execution to ensure logs go to the correct file.
    """
    with _active_runs_lock:
        ctx = _active_runs.get(chat_id)
        if ctx:
            _run_ctx.set(ctx)


def get_active_chat_ids() -> list:
    """Get list of currently active chat IDs for debugging."""
    with _active_runs_lock:
        return list(_active_runs.keys())
