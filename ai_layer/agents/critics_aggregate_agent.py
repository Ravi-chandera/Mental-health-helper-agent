from ai_layer.state_definitions import AgentState
from ai_layer.agents.blackboard import make_entry
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from ai_layer.utils.app_logger import get_logger


def critics_aggregate_node(state: AgentState) -> AgentState:
    """Aggregate results from parallel critics and prepare for supervisor decision."""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at critics aggregate node: {state}")
    
    # The state already contains results from both critics (they run in parallel)
    # This node just prepares the aggregated information for the supervisor
    safety_score = state.get('safety_score', 0.0)
    clinical_score = state.get('clinical_score', 0.0)
    empathy_score = state.get('empathy_score')
    
    empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "Not assessed"
    logger.info(f"[CRITICS_AGGREGATE] Safety: {safety_score:.2f}, Clinical: {clinical_score:.2f}, Empathy: {empathy_str}")
    
    # Disagreement / debate signal (simple heuristic)
    disagreement = abs((safety_score or 0.0) - (clinical_score or 0.0)) >= 0.35
    any_high = any((e.get("severity") or "").upper() == "HIGH" for e in (state.get("scratchpad_entries") or []))

    entries = []
    if disagreement or any_high:
        entries.append(
            make_entry(
                agent="CRITICS_AGGREGATE",
                severity="MEDIUM" if disagreement else "HIGH",
                issue_type="disagreement" if disagreement else "high_severity_flag",
                recommendation=(
                    "Resolve critic concerns before final drafting. If unclear, supervisor should ask targeted follow-ups."
                ),
                metadata={
                    "disagreement": disagreement,
                    "any_high": any_high,
                    "safety_score": safety_score,
                    "clinical_score": clinical_score,
                },
            )
        )

    # Legacy scratchpad: return a DELTA only (safe for operator.add fan-in).
    scratchpad_delta = (
        f"\n\n[CRITICS_AGGREGATE] safety={safety_score:.2f} clinical={clinical_score:.2f} empathy={empathy_str}"
        f" | disagreement={disagreement} high_flags={any_high}"
    )
    
    # Only return updated fields to keep fan-in merging safe
    new_state = {
        "scratchpad": scratchpad_delta,
        "scratchpad_entries": entries,
        # Trigger explicit debate step when critics materially disagree.
        "needs_debate": bool(disagreement),
        # Mark that we've completed critique for this draft version (prevents re-fanout spam).
        "last_critic_draft_version": int(state.get("draft_version", 0) or 0),
        "messages": [AIMessage(content=f"Critics aggregation complete. Safety: {safety_score:.2f}, Clinical: {clinical_score:.2f}")]
    }
    logger.info(f"OUTPUT: Critics aggregate state delta: {new_state}")
    return new_state
