from typing import Literal

from ai_layer.state_definitions import AgentState
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

def _has_meaningful_draft(state: AgentState) -> bool:
    draft = (state.get("current_draft") or "").strip()
    if not draft:
        return False
    lowered = draft.lower()
    if lowered in {"no draft available", "no cbt exercise content provided", "none", "n/a"}:
        return False
    return len(draft) >= 30



def route_after_critics_aggregate(state: AgentState) -> Literal["debate", "supervisor"]:
    """After aggregating critic results, always go to supervisor for decision."""
    # If critics disagree, run an explicit debate step before supervisor decides.
    if state.get("needs_debate", False) and state.get("debate_round", 0) < state.get("max_debate_rounds", 2):
        return "debate"
    return "supervisor"


def route_after_supervisor(state: AgentState) -> Literal[
    "draftsman",
    "safety_guardian",
    "clinical_critic",
    "debate",
    "human_review",
    "__end__",
]:
    """Route based on supervisor decision."""
    next_agent = state.get("next_agent", "").upper()
    has_draft = _has_meaningful_draft(state)
    allow_human_review_without_draft = bool(state.get("allow_human_review_without_draft", False))
    
    if next_agent == "DRAFTSMAN":
        return "draftsman"
    elif next_agent == "SAFETY_GUARDIAN":
        return "safety_guardian" if has_draft else "draftsman"
    elif next_agent == "CLINICAL_CRITIC":
        return "clinical_critic" if has_draft else "draftsman"
    elif next_agent == "HUMAN_REVIEW":
        # Ensure a draft exists before sending to human review, except for explicit scope gating.
        return "human_review" if (has_draft or allow_human_review_without_draft) else "draftsman"
    else:
        # Check if we should end or continue
        if state.get("is_complete", False) or state.get("human_approved", False):
            return "__end__"
        # Hard stop: prevent infinite loops
        if state.get("iteration_count", 0) >= state.get("max_iterations", 6) and state.get("current_draft"):
            return "human_review"
        # Default: if draft exists but scores are low, revise
        if state.get('current_draft'):
            if state.get('safety_score', 0.0) < 0.7 or state.get('clinical_score', 0.0) < 0.7:
                return "draftsman"
            else:
                return "human_review"
        # No draft yet, create one
        return "draftsman"


def route_after_human(state: AgentState) -> Literal["supervisor", "__end__"]:
    """After human review interrupt is resolved, route based on human decision."""
    # After interrupt resolution:
    # - If the human approved (or edited+approved), we end.
    # - Otherwise, remain in the workflow (typically loops back through supervisor).
    if state.get("human_approved", False) or state.get("is_complete", False):
        return "__end__"
    return "supervisor"