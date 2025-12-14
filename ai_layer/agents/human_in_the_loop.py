from ai_layer.state_definitions import AgentState
from langgraph.types import interrupt
from ai_layer.agents.blackboard import make_entry
from ai_layer.utils.app_logger import get_logger


def human_review_node(state: AgentState) -> AgentState:
    """Human-in-the-loop review point - interrupts graph execution for human input."""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at human review node: {state}")
    empathy_score = state.get('empathy_score')
    empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "Not assessed"

    logger.info(f"Preparing draft for human review | version={state.get('draft_version', 1)}")
    logger.info(f"Safety={state.get('safety_score', 0.0):.2f} Clinical={state.get('clinical_score', 0.0):.2f} Empathy={empathy_str} Iterations={state.get('iteration_count', 0)}")
    logger.info(f"Draft preview: {(state.get('current_draft', '') or '')[:300]}")

    review_summary = f"""
[HUMAN_REVIEW] Draft presented to human reviewer:
- Version: {state.get('draft_version', 1)}
- Safety Score: {state.get('safety_score', 0.0):.2f}
- Clinical Score: {state.get('clinical_score', 0.0):.2f}
- Empathy Score: {empathy_str}
- Iterations: {state.get('iteration_count', 0)}
- Draft length: {len(state.get('current_draft', ''))} characters

Waiting for human decision (approve/edit) via web interface...
"""

    # Legacy scratchpad: return DELTA only (safe for operator.add fan-in).
    scratchpad_delta = review_summary

    # INTERRUPT EXECUTION HERE - wait for human input.
    # NOTE: payload MUST be JSON-serializable (LangGraph interrupt requirement).
    human_decision = interrupt(
        {
            "type": "final_review",
            "message": "Please review the final response and choose Approve or Edit.",
            "final_markdown": state.get("current_draft", ""),
            "version": state.get("draft_version", 1),
            "safety_score": state.get("safety_score", 0.0),
            "clinical_score": state.get("clinical_score", 0.0),
            "empathy_score": empathy_score,
            "iteration_count": state.get("iteration_count", 0),
        }
    )

    # Execution resumes here after human provides input
    logger.info(f"[HUMAN_REVIEW] Received human decision: {human_decision}")

    # Normalize legacy payloads and new payloads:
    # - Legacy: {"approved": bool} or {"edited_content": str}
    # - New: {"action": "approve"} or {"action": "edit", "edited_content": str}
    decision: dict = human_decision if isinstance(human_decision, dict) else {}
    if decision.get("approved") is True:
        action = "approve"
    elif isinstance(decision.get("edited_content"), str) and decision.get("edited_content").strip():
        action = "edit"
    else:
        action = str(decision.get("action") or "").strip().lower()

    if action == "approve":
        new_state = {
            "scratchpad": scratchpad_delta,
            "scratchpad_entries": [
                make_entry(
                    agent="HUMAN_REVIEW",
                    severity="LOW",
                    issue_type="decision",
                    recommendation="Human approved the final response.",
                )
            ],
            "human_approved": True,
            "human_feedback": "",
            "is_complete": True,
            "next_agent": "__end__",
        }
        logger.info(f"OUTPUT: Human review state delta (approve): {new_state}")
        return new_state

    if action == "edit":
        edited = str(decision.get("edited_content") or "").strip()
        new_state = {
            "scratchpad": scratchpad_delta,
            "scratchpad_entries": [
                make_entry(
                    agent="HUMAN_REVIEW",
                    severity="LOW",
                    issue_type="decision",
                    recommendation="Human edited and approved the final response.",
                )
            ],
            "current_draft": edited,
            "human_approved": True,
            "human_feedback": "Human edited final response (stored as final).",
            "is_complete": True,
            "next_agent": "__end__",
        }
        logger.info(f"OUTPUT: Human review state delta (edit): {new_state}")
        return new_state

    # Unknown/missing action: halt completion (caller must resume with explicit action).
    new_state = {
        "scratchpad": scratchpad_delta,
        "scratchpad_entries": [
            make_entry(
                agent="HUMAN_REVIEW",
                severity="MEDIUM",
                issue_type="decision",
                recommendation="No valid human decision received; awaiting explicit approve/edit.",
            )
        ],
        "human_approved": False,
        "is_complete": False,
        "next_agent": "human_review",
    }
    logger.info(f"OUTPUT: Human review state delta (awaiting decision): {new_state}")
    return new_state