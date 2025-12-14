import asyncio
import json
import time
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional
import sys
import os
from pathlib import Path

# Setup paths before any imports - handles running from different directories
BACKEND_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = BACKEND_DIR.parent

# Ensure project root is in path for ai_layer imports
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Also add backend directory for local imports
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Add ai_layer directory specifically
AI_LAYER_DIR = PROJECT_ROOT / "ai_layer"
if str(AI_LAYER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_LAYER_DIR))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langgraph.types import Command

from ai_layer.utils.app_logger import current_log_path, end_run_logger, get_logger, start_run_logger
from database import db, Message
from flow_logger import log_event
from api_logger import log_api_request, log_api_response


class ChatRequest(BaseModel):
    user_id: Optional[str] = None
    thread_id: Optional[str] = None
    message: str
    draft: Optional[str] = None
    chat_id: Optional[str] = None
    # "process": start or continue a run
    # "resume": continue a previously checkpointed run (e.g., after server/client crash)
    # "accept"/"edit": handled by dedicated endpoints
    action: str = "process"  # "process", "resume", "accept", "edit"
    parent_message_id: Optional[str] = None  # For tracking edit iterations


class ChatResponse(BaseModel):
    chat_id: str
    message_id: str


def _apply_human_decision(graph, config, current_values: dict, decision: dict):
    """
    Persist a human decision (approve/edit) back into the checkpointed graph state.

    We mimic the post-interrupt logic of `human_review_node` so the graph can
    cleanly terminate or route back for revision without needing to fully
    re-stream the workflow.
    """
    empathy_score = current_values.get("empathy_score")
    empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "Not assessed"

    review_summary = f"""
[HUMAN_REVIEW] Decision recorded:
- Version: {current_values.get('draft_version', 1)}
- Safety Score: {current_values.get('safety_score', 0.0):.2f}
- Clinical Score: {current_values.get('clinical_score', 0.0):.2f}
- Empathy Score: {empathy_str}
- Iterations: {current_values.get('iteration_count', 0)}
- Decision: {"Approved" if decision.get("approved") else "Edited"}
"""

    updated_scratchpad = current_values.get("scratchpad", "") + review_summary
    is_approved = decision.get("approved", False)
    edited_content = decision.get("edited_content")

    updates = {
        "scratchpad": updated_scratchpad,
        "scratchpad_entries": (current_values.get("scratchpad_entries") or []) + [
            {
                "agent": "HUMAN_REVIEW",
                "severity": "LOW" if is_approved else "MEDIUM",
                "issue_type": "decision",
                "recommendation": "Human approved the draft." if is_approved else "Human edited the draft; revise accordingly.",
                "timestamp": datetime.now().isoformat(),
            }
        ],
        "human_feedback": "" if is_approved else f"User edited content: {edited_content}" if edited_content else "",
        "human_approved": is_approved,
        "is_complete": is_approved,
        "next_agent": "__end__" if is_approved else "supervisor",
        "completed_at": datetime.now().isoformat() if is_approved else current_values.get("completed_at"),
    }

    if edited_content:
        updates["current_draft"] = edited_content

    graph.update_state(config, updates)
    return graph.get_state(config)


app = FastAPI(title="CBT Agent Chat API")

# Log every API request/response to data/api.log.jsonl (best-effort).
@app.middleware("http")
async def api_logging_middleware(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()

    # Read body for logging (FastAPI caches this; safe to read once).
    body: object | None = None
    try:
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                body = raw.decode("utf-8", errors="replace")
    except Exception:
        body = None

    try:
        log_api_request(
            request_id=request_id,
            method=request.method,
            path=str(request.url.path),
            query_params=dict(request.query_params),
            body=body,
        )
    except Exception:
        pass

    response = await call_next(request)

    try:
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_api_response(
            request_id=request_id,
            method=request.method,
            path=str(request.url.path),
            status_code=int(getattr(response, "status_code", 0) or 0),
            duration_ms=duration_ms,
        )
    except Exception:
        pass

    return response

# Allow local dev from any origin; tighten for production deployments.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files from frontend/dist
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

@app.get("/")
async def serve_index():
    return FileResponse(str(FRONTEND_DIST / "index.html"))

@app.exception_handler(404)
async def custom_404_handler(request: Request, exc: HTTPException):
    # Fallback for SPA routing - serve index.html for unknown routes not starting with /api
    if not request.url.path.startswith("/api"):
        return FileResponse(str(FRONTEND_DIST / "index.html"))
    return JSONResponse({"detail": "Not found"}, status_code=404)


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "ts": time.time()}


@app.get("/api/chats")
async def get_chats():
    """Get all chats."""
    chats = db.get_all_chats()
    return {
        "chats": [
            {
                "id": c.id,
                "title": c.title,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "is_locked": bool(getattr(c, "is_locked", False)),
            }
            for c in chats
        ]
    }


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str):
    """Get a specific chat with its messages."""
    chat = db.get_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    messages = db.get_messages(chat_id)
    return {
        "chat": {
            "id": chat.id,
            "title": chat.title,
            "created_at": chat.created_at,
            "updated_at": chat.updated_at,
            "is_locked": bool(getattr(chat, "is_locked", False)),
        },
        "messages": [
            {
                "id": m.id,
                "thread_id": m.thread_id,
                "role": m.role,
                "content": m.content,
                "agent_name": m.agent_name,
                "message_type": m.message_type,
                "created_at": m.created_at,
                "iteration_count": m.iteration_count,
                "is_accepted": m.is_accepted,
                "parent_message_id": m.parent_message_id,
                "draft_version": m.draft_version
            }
            for m in messages
        ]
    }


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    """Delete a chat and all its messages."""
    db.delete_chat(chat_id)
    return {"success": True}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    """
    Process user input through the CBT agent graph and stream progress updates.
    Returns newline-delimited JSON (ndjson) chunks with agent names and status.
    """
    # IMPORTANT (resume semantics):
    # - LangGraph checkpointing keys off `thread_id`
    # - To reliably "resume exactly where left off", `thread_id` must be stable.
    # Default to `chat_id` so we can always recover state by chat.
    chat_id = request.chat_id or f"chat-{uuid.uuid4().hex[:8]}"
    thread_id = request.thread_id or chat_id
    # Keep run_id stable across resumes so logs stay in a single file.
    run_id = thread_id

    _, log_file = start_run_logger(
        question_id=chat_id,
        chat_id=chat_id,
        run_id=run_id,
    )
    run_logger = get_logger("api.chat")
    run_logger.info(
        "Chat request received",
        extra={
            "chat_id": chat_id,
            "thread_id": thread_id,
            "action": request.action,
            "message_length": len(request.message or ""),
            "log_file": str(log_file),
        },
    )

    log_event(
        "api.chat.request",
        {
            "chat_id": chat_id,
            "thread_id": thread_id,
            "action": request.action,
            "user_id": request.user_id,
            "message_len": len(request.message or ""),
            "has_draft": bool(request.draft),
            "parent_message_id": request.parent_message_id,
        },
    )

    # Ensure chat exists in database
    chat = db.get_chat(chat_id)
    if not chat:
        title = f"Chat {len(db.get_all_chats()) + 1}"
        db.create_chat(chat_id, title)
        chat = db.get_chat(chat_id)

    # If chat is locked, do not allow further input in the same chat thread.
    if chat and getattr(chat, "is_locked", False):
        async def locked_stream() -> AsyncGenerator[str, None]:
            try:
                payload = {
                    "type": "error",
                    "content": "This chat has been finalized and stored. Start a new chat to ask another question.",
                    "agent_name": "System",
                    "done": True,
                    "error": True,
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "chat_locked": True,
                    "can_resume": False,
                }
                run_logger.warning(
                    "Chat is locked; refusing new input",
                    extra={"chat_id": chat_id, "thread_id": thread_id},
                )
                yield json.dumps(payload) + "\n"
            finally:
                end_run_logger(run_id)
        return StreamingResponse(locked_stream(), media_type="application/x-ndjson")

    # Add user message to database (only for new messages, not edits/resumes)
    if request.action == "process" and not request.draft:
        user_message_id = f"msg-{uuid.uuid4().hex}"
        user_message = Message(
            id=user_message_id,
            chat_id=chat_id,
            thread_id=thread_id,
            role="user",
            content=request.message,
            created_at=datetime.now().isoformat(),
            iteration_count=0,
            is_accepted=False,
            parent_message_id=None,
            draft_version=1
        )
        db.add_message(user_message)

    async def event_stream() -> AsyncGenerator[str, None]:
        run_logger.info(
            "Starting streaming run",
            extra={"chat_id": chat_id, "thread_id": thread_id, "action": request.action},
        )
        try:
            import ai_layer.agent as agent
            graph = await agent.get_foundry_graph()
        except ImportError as e:
            error_payload = {
                "step": 1,
                "total_steps": 1,
                "content": f"Import Error: {str(e)}",
                "agent_name": "Error",
                "done": True,
                "final_markdown": None,
                "error": True,
                "chat_id": chat_id,
                "thread_id": thread_id,
                "can_resume": False,
            }
            yield json.dumps(error_payload) + "\n"
            log_event("api.chat.error", {"chat_id": chat_id, "thread_id": thread_id, "error": str(e)})
            run_logger.exception(
                "Import failed while starting graph",
                extra={"chat_id": chat_id, "thread_id": thread_id},
            )
            return

        # If the client disconnects mid-stream, stop work early to avoid leaking sockets/tasks.
        async def _client_disconnected() -> bool:
            try:
                return await request.is_disconnected()
            except Exception:
                return False

        # LangGraph runnable config; we also attach Langfuse callbacks if configured.
        config = {"configurable": {"thread_id": thread_id}}

        # Optional Langfuse tracing (best-effort; don't break streaming if not configured).
        langfuse_cm = None
        try:
            from ai_layer.utils.langfuse_tracing import get_langfuse_handler, start_langfuse_trace

            langfuse_handler = get_langfuse_handler()
            config["callbacks"] = [langfuse_handler]
            # Use thread_id as the trace_id so checkpoint-resumed runs attach to the same trace.
            # Use a distinct observation name per action for clarity in the UI.
            langfuse_cm = start_langfuse_trace(thread_id, f"cerina-foundry-{request.action}", request.message)
        except Exception:
            langfuse_cm = None

        existing_state = None
        # Fetch existing checkpointed state when resuming.
        if request.action in ("resume",):
            try:
                existing_state = await graph.aget_state(config)
            except Exception:
                existing_state = None

        # Start a run (new input) or resume from checkpoint.
        current_state = {
            "user_request": request.message,
            "current_draft": request.draft or "",
            # Start at version 0 when no draft is provided; Draftsman increments to v1.
            "draft_version": 0 if not request.draft else 1,
            "run_id": run_id,
            "iteration_count": 0,
            "max_iterations": 4,
            "last_critic_draft_version": 0,
            "query_id": chat_id,
            "created_at": datetime.now().isoformat(),
            "is_complete": False,
            "human_approved": False,
            "human_feedback": "",
            "next_agent": "supervisor",
            "scratchpad": "",
            "scratchpad_entries": [],
            "revision_checklist": [],
            "critic_followup_target": None,
            "critic_followup_questions": [],
            "safety_score": 0.0,
            "clinical_score": 0.0,
            "empathy_score": None,
            "draft_history": [request.draft] if request.draft else [],
            "needs_debate": False,
            "debate_round": 0,
            "max_debate_rounds": 2,
            "debate_summary": "",
        }

        # Resume semantics:
        # - ONLY resume when the caller explicitly asks (action == "resume").
        #   No auto-resume; UI will show a button on errors.
        should_resume = bool(
            request.action == "resume"
            and existing_state
            and existing_state.values
            and not existing_state.values.get("is_complete", False)
        )
        run_logger.info(
            "Graph ready",
            extra={
                "chat_id": chat_id,
                "thread_id": thread_id,
                "should_resume": bool(should_resume),
                "has_existing_state": bool(existing_state and existing_state.values),
            },
        )

        agent_display_names = {
            "supervisor": "Supervisor",
            "draftsman": "Draftsman",
            "safety_guardian": "Safety Guardian",
            "clinical_critic": "Clinical Critic",
            "critics_aggregate": "Critics Aggregate",
            "human_review": "Human Review"
        }

        current_agent = None
        step_count = 0
        last_entries_len = 0
        last_checklist_len = 0

        try:
            # If resuming from a checkpoint, LangGraph continues from the last saved state.
            # Otherwise start from provided initial state.
            run_input = None if should_resume else current_state

            # Stream only coarse-grained values (agent progress + trace),
            # and do NOT stream Draftsman tokens into the chat.
            def _emit(mode, chunk):
                    nonlocal current_agent, step_count, last_entries_len, last_checklist_len

                    if mode == "values":
                        state = chunk
                        next_agent = state.get("next_agent", "").lower()
                        out = []

                        # Emit structured trace entries (blackboard) as they appear.
                        entries = state.get("scratchpad_entries") or []
                        if isinstance(entries, list) and len(entries) > last_entries_len:
                            new_entries = entries[last_entries_len:]
                            last_entries_len = len(entries)
                            for e in new_entries[-25:]:
                                payload = {
                                    "type": "trace",
                                    "agent_name": (e.get("agent") or "AGENT").replace("_", " ").title(),
                                    "severity": e.get("severity", "UNKNOWN"),
                                    "issue_type": e.get("issue_type", "note"),
                                    "recommendation": e.get("recommendation", ""),
                                    "excerpt": e.get("excerpt"),
                                    "line_ref": e.get("line_ref"),
                                    "timestamp": e.get("timestamp"),
                                    "done": False,
                                    "chat_id": chat_id,
                                    "thread_id": thread_id,
                                }
                                log_event(
                                    "graph.trace",
                                    {
                                        "chat_id": chat_id,
                                        "thread_id": thread_id,
                                        "agent": e.get("agent"),
                                        "severity": e.get("severity"),
                                        "issue_type": e.get("issue_type"),
                                    },
                                )
                                out.append(json.dumps(payload) + "\n")

                        # Emit supervisor revision checklist changes (if present).
                        checklist = state.get("revision_checklist") or []
                        if isinstance(checklist, list) and len(checklist) > last_checklist_len:
                            last_checklist_len = len(checklist)
                            payload = {
                                "type": "plan",
                                "agent_name": "Supervisor",
                                "checklist": checklist[-20:],
                                "done": False,
                                "chat_id": chat_id,
                                "thread_id": thread_id,
                            }
                            log_event(
                                "graph.plan",
                                {
                                    "chat_id": chat_id,
                                    "thread_id": thread_id,
                                    "items": len(checklist),
                                },
                            )
                            out.append(json.dumps(payload) + "\n")

                        if next_agent and next_agent != current_agent and next_agent in agent_display_names:
                            current_agent = next_agent
                            step_count += 1
                            payload = {
                                "type": "status",
                                "step": step_count,
                                "total_steps": None,
                                "content": f"{agent_display_names[current_agent]} is analyzing...",
                                "agent_name": agent_display_names[current_agent],
                                "done": False,
                                "chat_id": chat_id,
                                "thread_id": thread_id,
                            }
                            log_event(
                                "graph.status",
                                {
                                    "chat_id": chat_id,
                                    "thread_id": thread_id,
                                    "step": step_count,
                                    "agent": current_agent,
                                },
                            )
                            run_logger.info(
                                "Agent transition",
                                extra={
                                    "chat_id": chat_id,
                                    "thread_id": thread_id,
                                    "agent": current_agent,
                                    "step": step_count,
                                },
                            )
                            out.append(json.dumps(payload) + "\n")
                        return out

                    return []

            # Run with optional Langfuse trace context
            if langfuse_cm is not None:
                with langfuse_cm as _span:
                    # Best-effort: annotate the trace with run context so Langfuse explains why a run may start mid-graph.
                    try:
                        _span.update_trace(
                            metadata={
                                "chat_id": chat_id,
                                "thread_id": thread_id,
                                "action": request.action,
                                "should_resume": bool(should_resume),
                            }
                        )
                    except Exception:
                        pass

                    async for mode, chunk in graph.astream(run_input, config=config, stream_mode=["values"]):
                        if await _client_disconnected():
                            return
                        for out in _emit(mode, chunk):
                            if await _client_disconnected():
                                return
                            yield out
            else:
                async for mode, chunk in graph.astream(run_input, config=config, stream_mode=["values"]):
                    if await _client_disconnected():
                        return
                    for out in _emit(mode, chunk):
                        if await _client_disconnected():
                            return
                        yield out

            # If the run paused at an interrupt, emit a "review required" payload and stop.
            checkpoint_after_stream = await graph.aget_state(config)
            if checkpoint_after_stream and getattr(checkpoint_after_stream, "tasks", None):
                for task in checkpoint_after_stream.tasks:
                    if getattr(task, "interrupts", None):
                        interrupt_data = task.interrupts[0].value if task.interrupts else {}
                        final_markdown = (
                            interrupt_data.get("final_markdown")
                            or interrupt_data.get("draft")
                            or ""
                        )

                        # Persist the proposed final response as a pending assistant message (NOT accepted yet).
                        assistant_message_id = f"msg-{uuid.uuid4().hex}"
                        pending_message = Message(
                            id=assistant_message_id,
                            chat_id=chat_id,
                            thread_id=thread_id,
                            role="assistant",
                            content=final_markdown,
                            agent_name="CBT Agent",
                            message_type="final_pending",
                            created_at=datetime.now().isoformat(),
                            iteration_count=int(interrupt_data.get("iteration_count", 0) or 0),
                            is_accepted=False,
                            parent_message_id=None,
                            draft_version=int(interrupt_data.get("version", 1) or 1),
                        )
                        db.add_message(pending_message)

                        payload = {
                            "type": "review",
                            "content": "Final response ready for review.",
                            "agent_name": "CBT Agent",
                            "done": True,
                            "final_markdown": final_markdown,
                            "review_required": True,
                            "interrupt_data": interrupt_data,
                            "message_id": assistant_message_id,
                            "chat_id": chat_id,
                            "thread_id": thread_id,
                        }
                        log_event(
                            "graph.interrupt.review",
                            {
                                "chat_id": chat_id,
                                "thread_id": thread_id,
                                "message_id": assistant_message_id,
                            },
                        )
                        run_logger.info(
                            "Checkpoint interrupt - review required",
                            extra={
                                "chat_id": chat_id,
                                "thread_id": thread_id,
                                "message_id": assistant_message_id,
                            },
                        )
                        yield json.dumps(payload) + "\n"
                        return

            # If the run completed without an interrupt, emit final (and store immediately).
            final_state = await graph.aget_state(config)
            final_values = final_state.values if final_state else {}
            final_draft = final_values.get("current_draft", "") or ""
            is_complete = bool(final_values.get("is_complete", False))
            last_agent = str(final_values.get("next_agent", "unknown")).lower()
            agent_name = agent_display_names.get(last_agent, last_agent.title())

            assistant_message_id = None
            if final_draft.strip():
                assistant_message_id = f"msg-{uuid.uuid4().hex}"
                assistant_message = Message(
                    id=assistant_message_id,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    role="assistant",
                    content=final_draft,
                    agent_name=agent_name,
                    message_type="markdown",
                    created_at=datetime.now().isoformat(),
                    iteration_count=int(final_values.get("iteration_count", 0) or 0),
                    is_accepted=True if is_complete else False,
                    parent_message_id=None,
                    draft_version=int(final_values.get("draft_version", 1) or 1),
                )
                db.add_message(assistant_message)
                if is_complete:
                    db.lock_chat(chat_id)

            payload = {
                "type": "final",
                "content": f"{agent_name} completed processing",
                "agent_name": agent_name,
                "done": True,
                "final_markdown": final_draft,
                "is_complete": is_complete,
                "message_id": assistant_message_id,
                "chat_id": chat_id,
                "thread_id": thread_id,
            }
            run_logger.info(
                "Run completed",
                extra={
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "is_complete": is_complete,
                    "final_draft_len": len(final_draft or ""),
                    "log_path": str(current_log_path() or ""),
                },
            )
            yield json.dumps(payload) + "\n"
            return

        except asyncio.CancelledError:
            # Client dropped connection or server is shutting down.
            return
        except Exception as e:
            # Surface the error; do NOT auto-resume.
            checkpoint_state = None
            try:
                checkpoint_state = await graph.aget_state(config)
            except Exception:
                checkpoint_state = None

            can_resume = bool(
                checkpoint_state
                and checkpoint_state.values
                and not checkpoint_state.values.get("is_complete", False)
            )
            error_payload = {
                "type": "error",
                "content": f"Agent failed: {str(e)}",
                "agent_name": "Error",
                "done": True,
                "error": True,
                "chat_id": chat_id,
                "thread_id": thread_id,
                "can_resume": can_resume,
            }
            yield json.dumps(error_payload) + "\n"
            log_event("graph.error", {"chat_id": chat_id, "thread_id": thread_id, "error": str(e), "can_resume": can_resume})
            run_logger.exception(
                "Run failed",
                extra={
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "can_resume": can_resume,
                },
            )
            return
        finally:
            end_run_logger(run_id)

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/api/chats/{chat_id}/accept")
@app.post("/api/chat/{chat_id}/accept")
async def accept_chat_result(chat_id: str, request: dict = None):
    """Approve the pending final response, resume the interrupt, store it, and lock the chat."""
    try:
        request = request or {}
        thread_id = request.get("thread_id") if isinstance(request, dict) else None
        thread_id = thread_id or chat_id
        message_id = request.get("message_id") if isinstance(request, dict) else None
        # Prevent approving if already locked.
        chat = db.get_chat(chat_id)
        if chat and getattr(chat, "is_locked", False):
            return {"success": False, "error": "Chat already finalized", "chat_locked": True}

        import ai_layer.agent as agent
        graph = agent.get_foundry_graph_sync()

        config = {"configurable": {"thread_id": thread_id}}

        # Resume the interrupt via Command(resume=...), per LangGraph docs.
        graph.invoke(Command(resume={"action": "approve"}), config=config)

        # Read the final state and store the final response as accepted.
        state = graph.get_state(config)
        values = state.values if state and state.values else {}
        current_draft = (values.get("current_draft") or "").strip()
        if not current_draft:
            return {"success": False, "error": "No final response available to store"}

        # Accept the pending message by id (preferred), otherwise accept the most recent pending one.
        if message_id:
            db.accept_message(message_id)
            final_message_id = message_id
        else:
            last_message = db.get_last_message(chat_id)
            if last_message and last_message.role == "assistant" and not last_message.is_accepted:
                db.accept_message(last_message.id)
                final_message_id = last_message.id
            else:
                last_message = None
                final_message_id = None

        if not final_message_id:
            final_message_id = f"msg-{uuid.uuid4().hex}"
            db.add_message(
                Message(
                    id=final_message_id,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    role="assistant",
                    content=current_draft,
                    agent_name="CBT Agent",
                    message_type="markdown",
                    created_at=datetime.now().isoformat(),
                    iteration_count=int(values.get("iteration_count", 0) or 0),
                    is_accepted=True,
                    parent_message_id=None,
                    draft_version=int(values.get("draft_version", 1) or 1),
                )
            )

        db.lock_chat(chat_id)
        log_event(
            "api.accept.success",
            {"chat_id": chat_id, "thread_id": thread_id, "message_id": final_message_id},
        )
        return {
            "success": True,
            "chat_id": chat_id,
            "thread_id": thread_id,
            "message_id": final_message_id,
            "stored": True,
            "chat_locked": True,
        }
    except Exception as e:
        log_event("api.accept.error", {"chat_id": chat_id, "error": str(e)})
        return {"success": False, "error": str(e)}


@app.post("/api/chats/{chat_id}/edit")
@app.post("/api/chat/{chat_id}/edit")
async def edit_chat_result(chat_id: str, request: dict):
    """Edit the pending final response, resume the interrupt, store edited response, and lock the chat."""
    try:
        edited_content = request.get("edited_content", "").strip()
        if not edited_content:
            log_event("api.edit.miss", {"chat_id": chat_id, "reason": "empty"})
            return {"success": False, "error": "Edited content is required"}
        thread_id = request.get("thread_id") or chat_id
        message_id = request.get("message_id")

        # Prevent editing if already locked.
        chat = db.get_chat(chat_id)
        if chat and getattr(chat, "is_locked", False):
            return {"success": False, "error": "Chat already finalized", "chat_locked": True}

        import ai_layer.agent as agent
        graph = agent.get_foundry_graph_sync()

        config = {"configurable": {"thread_id": thread_id}}

        # Resume the interrupt via Command(resume=...), per LangGraph docs.
        graph.invoke(Command(resume={"action": "edit", "edited_content": edited_content}), config=config)

        # Store edited content as accepted.
        if message_id:
            db.update_message_content(message_id, edited_content)
            db.accept_message(message_id)
            final_message_id = message_id
        else:
            last_message = db.get_last_message(chat_id)
            if last_message and last_message.role == "assistant" and not last_message.is_accepted:
                db.update_message_content(last_message.id, edited_content)
                db.accept_message(last_message.id)
                final_message_id = last_message.id
            else:
                final_message_id = f"msg-{uuid.uuid4().hex}"
                db.add_message(
                    Message(
                        id=final_message_id,
                        chat_id=chat_id,
                        thread_id=thread_id,
                        role="assistant",
                        content=edited_content,
                        agent_name="CBT Agent",
                        message_type="markdown",
                        created_at=datetime.now().isoformat(),
                        iteration_count=0,
                        is_accepted=True,
                        parent_message_id=None,
                        draft_version=1,
                    )
                )

        db.lock_chat(chat_id)

        # Best-effort: update Langfuse trace output to match the edited final message.
        # This endpoint runs AFTER the agent execution, so callbacks won't capture it.
        try:
            from ai_layer.utils.langfuse_tracing import log_ui_edit_to_langfuse

            log_ui_edit_to_langfuse(
                trace_id=chat_id,
                thread_id=thread_id,
                message_id=final_message_id,
                edited_content=edited_content,
            )
        except Exception:
            pass

        log_event(
            "api.edit.success",
            {"chat_id": chat_id, "thread_id": thread_id, "edited_len": len(edited_content)},
        )
        return {
            "success": True,
            "chat_id": chat_id,
            "thread_id": thread_id,
            "message_id": final_message_id,
            "stored": True,
            "chat_locked": True,
        }
    except Exception as e:
        log_event("api.edit.error", {"chat_id": chat_id, "error": str(e)})
        return {"success": False, "error": str(e)}


@app.post("/api/chat/sync")
async def chat_sync(request: ChatRequest) -> dict:
    """
    Process user input through the CBT agent graph and return final result (no streaming).
    Useful for testing or when streaming is not needed.
    """
    # Stable thread_id is required for checkpoint-based resume semantics.
    chat_id = request.chat_id or f"chat-sync-{uuid.uuid4().hex[:8]}"
    thread_id = request.thread_id or chat_id
    run_id = thread_id

    _, log_file = start_run_logger(
        question_id=chat_id,
        chat_id=chat_id,
        run_id=run_id,
    )
    run_logger = get_logger("api.chat_sync")
    run_logger.info(
        "Sync chat request received",
        extra={
            "chat_id": chat_id,
            "thread_id": thread_id,
            "action": request.action,
            "message_length": len(request.message or ""),
            "log_file": str(log_file),
        },
    )

    try:
        # Ensure chat exists in database
        chat = db.get_chat(chat_id)
        if not chat:
            title = f"Sync Chat {len(db.get_all_chats()) + 1}"
            db.create_chat(chat_id, title)

        # Add user message to database
        user_message_id = f"msg-{uuid.uuid4().hex}"
        user_message = Message(
            id=user_message_id,
            chat_id=chat_id,
            thread_id=thread_id,
            role="user",
            content=request.message,
            created_at=datetime.now().isoformat(),
            iteration_count=0,
            is_accepted=False,
            parent_message_id=None,
            draft_version=1,
        )
        db.add_message(user_message)

        try:
            # Lazy import of agent module to avoid slow startup
            import ai_layer.agent as agent

            # Get the compiled graph with persistence
            graph = agent.get_foundry_graph_sync()
        except ImportError as e:
            run_logger.exception(
                "Import failed during sync chat",
                extra={"chat_id": chat_id, "thread_id": thread_id},
            )
            return {"success": False, "error": f"Import Error: {str(e)}"}

        # Check if we have existing checkpointed state for this chat/thread
        existing_state = None
        config = {"configurable": {"thread_id": thread_id}}
        try:
            existing_state = graph.get_state(config)
        except Exception:
            existing_state = None

        # Decide whether to resume or start fresh.
        should_resume = False
        if existing_state and existing_state.values and not existing_state.values.get("is_complete", False):
            if request.action in ("resume", "process"):
                should_resume = True

        run_logger.info(
            "Sync graph ready",
            extra={
                "chat_id": chat_id,
                "thread_id": thread_id,
                "should_resume": bool(should_resume),
                "has_existing_state": bool(existing_state and existing_state.values),
            },
        )

        if not should_resume:
            current_state = {
                "user_request": request.message,
                "current_draft": request.draft or "",
                # Start at version 0 when no draft is provided; Draftsman increments to v1.
                "draft_version": 0 if not request.draft else 1,
                "run_id": run_id,
                "iteration_count": 0,
                "max_iterations": 4,
                "last_critic_draft_version": 0,
                "query_id": chat_id,
                "created_at": datetime.now().isoformat(),
                "is_complete": False,
                "human_approved": False,
                "human_feedback": "",
                "next_agent": "supervisor",
                "scratchpad": "",
                "scratchpad_entries": [],
                "revision_checklist": [],
                "critic_followup_target": None,
                "critic_followup_questions": [],
                "safety_score": 0.0,
                "clinical_score": 0.0,
                "empathy_score": None,
                "draft_history": [request.draft] if request.draft else [],
                "needs_debate": False,
                "debate_round": 0,
                "max_debate_rounds": 2,
                "debate_summary": "",
            }
        else:
            current_state = None

        # Track agent progress (for logging)
        agent_progress = []

        # Run the graph to completion
        try:
            run_input = None if should_resume else current_state
            for event in graph.stream(run_input, config=config, stream_mode="values"):
                state = event
                next_agent = state.get("next_agent", "").lower()

                # Track agent changes
                if next_agent and next_agent not in [p["agent"] for p in agent_progress]:
                    agent_progress.append(
                        {
                            "agent": next_agent,
                            "timestamp": datetime.now().isoformat(),
                        }
                    )

            # Get final state
            final_config = {"configurable": {"thread_id": thread_id}}
            final_state = graph.get_state(final_config)

            if final_state and final_state.values:
                final_draft = final_state.values.get("current_draft", "")
                is_complete = final_state.values.get("is_complete", False)
                last_agent = final_state.values.get("next_agent", "unknown").lower()

                # Only add assistant message if we have a meaningful result
                if final_draft.strip():
                    assistant_message_id = f"msg-{uuid.uuid4().hex}"
                    current_iteration = final_state.values.get("iteration_count", 0)

                    assistant_message = Message(
                        id=assistant_message_id,
                        chat_id=chat_id,
                        thread_id=thread_id,
                        role="assistant",
                        content=final_draft,
                        agent_name=last_agent.title(),
                        message_type="markdown",
                        created_at=datetime.now().isoformat(),
                        iteration_count=current_iteration,
                        is_accepted=False,
                        parent_message_id=None,
                        draft_version=current_iteration + 1,
                    )
                    db.add_message(assistant_message)

                    result = {
                        "success": True,
                        "chat_id": chat_id,
                        "message_id": assistant_message_id,
                        "content": final_draft,
                        "agent_progress": agent_progress,
                        "safety_score": final_state.values.get("safety_score", 0.0),
                        "clinical_score": final_state.values.get("clinical_score", 0.0),
                        "empathy_score": final_state.values.get("empathy_score"),
                        "iteration_count": current_iteration,
                        "is_complete": is_complete,
                    }
                    run_logger.info(
                        "Sync run completed",
                        extra={
                            "chat_id": chat_id,
                            "thread_id": thread_id,
                            "is_complete": is_complete,
                            "final_draft_len": len(final_draft or ""),
                            "log_path": str(current_log_path() or ""),
                        },
                    )
                    return result

                run_logger.info(
                    "Sync run finished without final draft",
                    extra={"chat_id": chat_id, "thread_id": thread_id},
                )
                return {
                    "success": True,
                    "chat_id": chat_id,
                    "content": "",
                    "agent_progress": agent_progress,
                    "message": "Processing completed - no final result yet",
                    "is_complete": False,
                }

        except Exception as e:
            run_logger.exception(
                "Sync run failed during graph execution",
                extra={"chat_id": chat_id, "thread_id": thread_id},
            )
            return {"success": False, "error": str(e), "chat_id": chat_id}
    finally:
        end_run_logger(run_id)


@app.get("/api/chats/{chat_id}/state")
async def get_chat_state(chat_id: str, thread_id: Optional[str] = None):
    """Fetch the latest checkpointed graph state for a chat/thread."""
    try:
        import ai_layer.agent as agent

        graph = agent.get_foundry_graph_sync()
        resolved_thread_id = thread_id or chat_id
        config = {"configurable": {"thread_id": resolved_thread_id}}

        state = graph.get_state(config)
        if not state or not state.values:
            log_event("api.state.miss", {"chat_id": chat_id, "thread_id": resolved_thread_id})
            return {"success": False, "error": "No checkpointed state found"}

        values = state.values
        log_event(
            "api.state.success",
            {
                "chat_id": chat_id,
                "thread_id": resolved_thread_id,
                "is_complete": bool(values.get("is_complete", False)),
                "draft_len": len(values.get("current_draft", "") or ""),
            },
        )
        return {
            "success": True,
            "state": {
                "thread_id": resolved_thread_id,
                "current_draft": values.get("current_draft", ""),
                "draft_version": values.get("draft_version", 1),
                "iteration_count": values.get("iteration_count", 0),
                "safety_score": values.get("safety_score", 0.0),
                "clinical_score": values.get("clinical_score", 0.0),
                "empathy_score": values.get("empathy_score"),
                "human_approved": values.get("human_approved", False),
                "is_complete": values.get("is_complete", False),
                "updated_at": values.get("completed_at") or values.get("created_at"),
            },
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/chats/{chat_id}/last-accepted")
async def get_last_accepted_message(chat_id: str):
    """Get the last accepted message for a chat."""
    message = db.get_last_accepted_message(chat_id)
    if message:
        return {
            "id": message.id,
            "content": message.content,
            "agent_name": message.agent_name,
            "created_at": message.created_at,
            "iteration_count": message.iteration_count,
            "draft_version": message.draft_version
        }
    return {"error": "No accepted message found"}


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    # Allow overriding the port (useful for environments where 8000 is already taken).
    port = int(os.getenv("PORT", "8000"))
    # On Windows, running with reload + streaming endpoints can quickly exhaust sockets.
    # Enable only when you really need hot reload.
    reload = os.getenv("UVICORN_RELOAD", "0") == "1"
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=reload)

