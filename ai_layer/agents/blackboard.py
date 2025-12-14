from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from ai_layer.state_definitions import ScratchpadEntry, RevisionChecklistItem
from ai_layer.utils.app_logger import get_logger


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_entry(
    *,
    agent: str,
    severity: str,
    issue_type: str,
    recommendation: str,
    excerpt: str | None = None,
    line_ref: str | None = None,
    metadata: dict | None = None,
) -> ScratchpadEntry:
    entry: ScratchpadEntry = {
        "agent": agent,
        "severity": severity,
        "issue_type": issue_type,
        "recommendation": recommendation,
        "timestamp": now_iso(),
    }
    if excerpt:
        entry["excerpt"] = excerpt
    if line_ref:
        entry["line_ref"] = line_ref
    if metadata:
        entry["metadata"] = metadata
    return entry


def format_entries_for_context(
    entries: Iterable[ScratchpadEntry],
    *,
    limit: int = 20,
    chat_id: str | None = None,
) -> str:
    """
    Create a compact, model-friendly text view of the structured blackboard.
    """
    logger = get_logger(__name__, chat_id=chat_id) if chat_id else get_logger(__name__)
    logger.info(f"Formatting entries for context: INPUT: {entries}")
    items = list(entries)[-limit:]
    if not items:
        return "(no scratchpad entries)"
    lines: list[str] = []
    for i, e in enumerate(items, start=1):
        agent = e.get("agent", "UNKNOWN")
        sev = e.get("severity", "UNKNOWN")
        itype = e.get("issue_type", "unknown")
        line_ref = e.get("line_ref", "")
        excerpt = e.get("excerpt", "")
        rec = e.get("recommendation", "")
        parts = [f"{i}. [{agent}] {sev} / {itype}"]
        if line_ref:
            parts.append(f"ref={line_ref}")
        if excerpt:
            parts.append(f"excerpt={excerpt}")
        if rec:
            parts.append(f"recommendation={rec}")
        lines.append(" | ".join(parts))
    logger.info(f"Formatted entries for context: OUTPUT: {'####'.join(lines)}")
    return "\n".join(lines)


def format_checklist(checklist: list[RevisionChecklistItem] | None, *, chat_id: str | None = None) -> str:
    logger = get_logger(__name__, chat_id=chat_id) if chat_id else get_logger(__name__)
    logger.info(f"Formatting checklist: INPUT: {checklist}")
    if not checklist:
        return "(no revision checklist)"
    lines = []
    for i, item in enumerate(checklist, start=1):
        pid = item.get("id", f"item-{i}")
        prio = item.get("priority", "P1")
        action = item.get("action", "")
        ac = item.get("acceptance_criteria", "")
        sources = ", ".join(item.get("source_agents", []) or [])
        lines.append(f"{i}. {pid} [{prio}] action={action} | acceptance={ac} | sources={sources}")
    logger.info(f"Formatted checklist: OUTPUT: {'###'.join(lines)}")
    return "\n".join(lines)


