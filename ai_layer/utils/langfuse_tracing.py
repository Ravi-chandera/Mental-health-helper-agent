"""Langfuse tracing helpers for the Cerina Protocol Foundry graph.

Assumes environment variables LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY /
LANGFUSE_BASE_URL are already set (per user instructions)."""

from __future__ import annotations

from langfuse import get_client
from langfuse.langchain import CallbackHandler

# Single shared client; relies on env vars already being loaded by the app.
_langfuse_client = get_client()


def get_langfuse_handler() -> CallbackHandler:
    """Return a fresh LangChain callback handler for Langfuse tracing."""
    return CallbackHandler()


def start_langfuse_trace(trace_id: str, name: str, input_data: str):
    """Start a Langfuse trace context manager bound to the given trace id.

    Returns the context manager; use `with ... as span:` to enter.
    """
    return _langfuse_client.start_as_current_observation(
        name=name,
        trace_context={"trace_id": trace_id},
        input=input_data,
    )


def log_ui_edit_to_langfuse(
    *,
    trace_id: str,
    thread_id: str | None,
    message_id: str | None,
    edited_content: str,
) -> None:
    """
    Best-effort logging for UI edits of the final assistant message.

    Why this exists:
    - The initial agent run is traced via LangChain callbacks during graph execution.
    - UI edits happen AFTER the run, so they must be logged explicitly.

    Behavior:
    - Creates a lightweight observation ("cerina-ui-edit") under the existing trace_id.
    - Updates the TRACE output to the edited content so the Langfuse trace reflects the final text.
    - Never raises (safe to call in API paths).
    """
    try:
        # Create an observation linked to the existing trace id.
        with start_langfuse_trace(trace_id, "cerina-ui-edit", edited_content) as span:
            meta = {
                "source": "ui_edit",
                "thread_id": thread_id,
                "message_id": message_id,
                "edited_len": len(edited_content or ""),
            }
            # Ensure the trace-level output reflects the user's edited final message.
            span.update_trace(output=edited_content, metadata=meta)
    except Exception:
        return

