import json
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from ai_layer.agents.prompts import Prompt
from ai_layer.state_definitions import AgentState
from ai_layer.model.model_definition import llm_model
from ai_layer.agents.blackboard import format_entries_for_context, make_entry
from ai_layer.utils.app_logger import get_logger


def _has_meaningful_draft(state: AgentState) -> bool:
    """True iff the current draft looks like an actual CBT draft (not empty/placeholder)."""
    draft = (state.get("current_draft") or "").strip()
    if not draft:
        return False
    lowered = draft.lower()
    # Common placeholders we never want to treat as a real draft.
    placeholders = {
        "no draft available",
        "no cbt exercise content provided",
        "none",
        "n/a",
    }
    if lowered in placeholders:
        return False
    # Guard against accidental very-short non-content.
    return len(draft) >= 30


def _is_out_of_scope_reason(reason: str) -> bool:
    """Heuristic marker for out-of-scope routing decisions.

    We instruct the Supervisor prompt to prefix out-of-scope reasons with 'OUT_OF_SCOPE:'.
    This keeps the change backwards-compatible and avoids adding new required fields.
    """
    r = (reason or "").strip().lower()
    if not r:
        return False
    return (
        r.startswith("out_of_scope:")
        or "out of scope" in r
        or "non-psych" in r
        or "not psychological" in r
        or "not mental health" in r
    )



def router_for_superviser(state: AgentState, next_agent: str, reason: str = ""):
    valid_agents = ["DRAFTSMAN", "SAFETY_GUARDIAN", "CLINICAL_CRITIC", "DEBATE", "HUMAN_REVIEW", "__end__"]

    # Normalize / validate
    next_agent = (next_agent or "").strip().upper()
    has_draft = _has_meaningful_draft(state)

    # Hard preconditions: never route to critics without a meaningful draft.
    if not has_draft:
        # Allow HUMAN_REVIEW without a draft for explicit out-of-scope gating decisions.
        if next_agent == "HUMAN_REVIEW" and _is_out_of_scope_reason(reason):
            return "HUMAN_REVIEW"
        return "DRAFTSMAN"

    if next_agent not in valid_agents:
        # Deterministic fallback logic
        if not (state.get("scratchpad_entries") or []):
            next_agent = "DRAFTSMAN"
        elif state.get("needs_debate", False) and state.get("debate_round", 0) < state.get("max_debate_rounds", 2):
            next_agent = "DEBATE"
        elif state.get("iteration_count", 0) >= state.get("max_iterations", 6):
            next_agent = "HUMAN_REVIEW"
        elif state.get('safety_score', 0.0) < 0.7 or state.get('clinical_score', 0.0) < 0.7:
            next_agent = "DRAFTSMAN"
        else:
            next_agent = "HUMAN_REVIEW"
    return next_agent


def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor manages entire system"""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at supervisor node: {state}")
    logger.info(f"  - Draft exists: {_has_meaningful_draft(state)}")
    logger.info(f"  - Safety score: {state.get('safety_score', 0.0):.2f}")
    logger.info(f"  - Clinical score: {state.get('clinical_score', 0.0):.2f}")
    logger.info(f"  - Iteration: {state.get('iteration_count', 0)}")
    
    # Build context for supervisor decision
    empathy_score = state.get('empathy_score')
    empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "Not assessed"
    entries_view = format_entries_for_context(
        state.get("scratchpad_entries", []),
        limit=25,
        chat_id=state.get("query_id"),
    )
    # Ensure the supervisor (and demo router) can reliably detect draft presence.
    current_draft = (state.get("current_draft") or "").strip()
    draft_preview = current_draft[:200] if _has_meaningful_draft(state) else "None"
    human_message_with_dynamic_context = f"""Current State:
- User Request: {state['user_request']}
- Draft Version: {state.get('draft_version', 0)}
- Current Draft: {draft_preview}...
- Structured Blackboard Entries (recent):
{entries_view}
- Safety Score: {state.get('safety_score', 0.0)}
- Clinical Score: {state.get('clinical_score', 0.0)}
- Empathy Score: {empathy_str}
- Iteration Count: {state.get('iteration_count', 0)}
- Human Approved: {state.get('human_approved', False)}

Decide next_agent and produce a revision_checklist (even if empty). Return ONLY JSON.
"""
    
    logger.info(f"Supervisor Dynamic Input: {human_message_with_dynamic_context}")
    messages = [
        SystemMessage(content=Prompt.SUPERVISOR_SYSTEM_PROMPT),
        HumanMessage(content=human_message_with_dynamic_context)
    ]
    logger.info(f"Supervisor Messages: {messages}")
    
    response = llm_model.invoke(
        messages,
        config={"run_name": "agent.supervisor", "tags": ["agent:supervisor"]},
    )
    logger.info(f"Supervisor Response: {response}")
    raw = (response.content or "").strip()

    # Parse supervisor JSON (fallback to deterministic routing if it fails)
    next_agent = ""
    reason = ""
    revision_checklist = []
    followup_target = None
    followup_questions = []
    try:
        payload = json.loads(raw)
        next_agent = str(payload.get("next_agent", "")).strip().upper()
        reason = str(payload.get("reason", "")).strip()
        revision_checklist = payload.get("revision_checklist", []) or []
        followup = payload.get("followup")
        if isinstance(followup, dict):
            followup_target = str(followup.get("target", "")).strip().upper() or None
            followup_questions = followup.get("questions", []) or []
    except Exception:
        next_agent = ""

    next_agent = router_for_superviser(state, next_agent, reason=reason)

    # If this is an explicit out-of-scope gate, ensure HUMAN_REVIEW can proceed even without a draft.
    out_of_scope_gate = bool(next_agent == "HUMAN_REVIEW" and not _has_meaningful_draft(state) and _is_out_of_scope_reason(reason))
    allow_human_review_without_draft = bool(out_of_scope_gate)

    # Provide a minimal human-review "draft" so the UI has something meaningful to show.
    out_of_scope_summary_draft = ""
    if out_of_scope_gate:
        out_of_scope_summary_draft = (
            "This request was routed to HUMAN_REVIEW because it appears out of scope for the CBT/psychological-support agent.\n\n"
            f"Reason: {reason}\n\n"
            f"Original user request:\n{state.get('user_request', '')}\n"
        ).strip()

    # Hard stop override: if we've hit max iterations and have a draft, escalate to human review.
    if state.get("current_draft") and state.get("iteration_count", 0) >= state.get("max_iterations", 6):
        next_agent = "HUMAN_REVIEW"

    if next_agent in ("SAFETY_GUARDIAN", "CLINICAL_CRITIC") and not followup_target:
        followup_target = next_agent
        followup_questions = ["Please clarify the top 1-3 highest-risk issues and the exact edits needed to resolve them."]
    
    logger.info(f"[SUPERVISOR] Routing to: {next_agent}")
    
    # Return only changed fields to avoid touching immutable fields (e.g., user_request)
    result: AgentState = {
        "next_agent": next_agent,
        "revision_checklist": revision_checklist,
        "critic_followup_target": followup_target,
        "critic_followup_questions": followup_questions,
        # Legacy scratchpad: return DELTA only (safe for operator.add fan-in).
        "scratchpad": f"\n[SUPERVISOR] next_agent={next_agent} reason={reason or 'n/a'}",
        "scratchpad_entries": [
            make_entry(
                agent="SUPERVISOR",
                severity="LOW",
                issue_type="decision",
                recommendation=f"Routed to {next_agent}. {reason}".strip(),
                metadata={"raw": raw[:500], "allow_human_review_without_draft": allow_human_review_without_draft},
            )
        ],
        "messages": [AIMessage(content=f"Supervisor routed to {next_agent}")]
    }

    if allow_human_review_without_draft:
        result["allow_human_review_without_draft"] = True
    if out_of_scope_summary_draft:
        # Only set if there isn't already a meaningful draft.
        if not _has_meaningful_draft(state):
            result["current_draft"] = out_of_scope_summary_draft
            result["draft_version"] = int(state.get("draft_version", 0) or 0)

    logger.info(f"OUTPUT: Supervisor state delta: {result}")
    return result