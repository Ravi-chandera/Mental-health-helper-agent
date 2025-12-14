"""
Clinical Critic Agent

A node for evaluating the clinical quality of CBT exercises. It evaluates:
- Clinical soundness
- Empathy
- Structure
- Therapeutic appropriateness
It returns scores and analysis for integration within the agent pipeline.
"""

import json
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from ai_layer.model.model_definition import llm_model
from ai_layer.agents.prompts import Prompt
from ai_layer.state_definitions import AgentState
from ai_layer.agents.blackboard import make_entry
from ai_layer.utils.app_logger import get_logger


def clinical_critic_node(state: AgentState) -> AgentState:
    """Evaluates clinical quality of a CBT exercise."""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at clinical critic node: {state}")

    followup = ""
    if (state.get("critic_followup_target") or "").upper() == "CLINICAL_CRITIC" and state.get("critic_followup_questions"):
        followup = (
            "\n\nFOLLOW-UP QUESTIONS FROM SUPERVISOR (answer these explicitly in your JSON):\n"
            + "\n".join([f"- {q}" for q in state.get("critic_followup_questions", [])])
        )

    prompt = f"""Evaluate the following CBT exercise for clinical quality and return ONLY valid JSON per the system instructions:

User Request: {state['user_request']}

Current Draft:
{state.get('current_draft', 'No draft available')}

Assess:
1. Clinical soundness (CBT methodology)
2. Empathy and tone
3. Structure and clarity
4. Therapeutic appropriateness
{followup}
"""
    logger.info(f"Clinical critic Dynamic Input: {prompt}")
    messages = [
        SystemMessage(content=Prompt.CLINICAL_CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    logger.info(f"Clinical critic Messages: {messages}")

    response = llm_model.invoke(
        messages,
        config={"run_name": "agent.clinical_critic", "tags": ["agent:clinical_critic"]},
    )
    raw = response.content.strip()
    logger.info(f"Clinical critic Raw Output: {raw}")
    clinical_score = 0.5
    empathy_score = None
    issues = []
    strengths = []
    parse_error = None
    try:
        payload = json.loads(raw)
        clinical_score = float(payload.get("clinical_score", clinical_score))
        clinical_score = max(0.0, min(1.0, clinical_score))
        if payload.get("empathy_score") is not None:
            empathy_score = float(payload.get("empathy_score"))
            empathy_score = max(0.0, min(1.0, empathy_score))
        issues = payload.get("issues", []) or []
        strengths = payload.get("strengths", []) or []
    except Exception as e:
        parse_error = str(e)

    new_entries = []
    if parse_error:
        new_entries.append(
            make_entry(
                agent="CLINICAL_CRITIC",
                severity="HIGH",
                issue_type="parse_error",
                excerpt=(raw[:300] + "...") if len(raw) > 300 else raw,
                recommendation="Return ONLY valid JSON matching the requested schema (no markdown, no extra text).",
                metadata={"error": parse_error},
            )
        )
    else:
        # Strengths as low-severity entries (useful for preserving good parts during revision)
        for s in strengths:
            if isinstance(s, str) and s.strip():
                new_entries.append(
                    make_entry(
                        agent="CLINICAL_CRITIC",
                        severity="LOW",
                        issue_type="strength",
                        recommendation=s.strip(),
                    )
                )

        for issue in issues:
            new_entries.append(
                make_entry(
                    agent="CLINICAL_CRITIC",
                    severity=str(issue.get("severity", "MEDIUM")).upper(),
                    issue_type=str(issue.get("issue_type", "clinical")),
                    excerpt=issue.get("excerpt"),
                    line_ref=issue.get("line_ref"),
                    recommendation=str(issue.get("recommendation", "")).strip() or "Improve clinical soundness, clarity, or tone as specified.",
                    metadata={"confidence": issue.get("confidence"), "rationale": issue.get("rationale")},
                )
            )

    # Legacy scratchpad: return a DELTA only (safe for operator.add fan-in).
    scratchpad_delta = f"\n\n[CLINICAL_CRITIC] clinical_score={clinical_score:.2f} empathy_score={('' if empathy_score is None else f'{empathy_score:.2f}')} | entries={len(new_entries)}"

    logger.info(f"[CLINICAL_CRITIC] Clinical score: {clinical_score:.2f}")
    if empathy_score is not None:
        logger.info(f"[CLINICAL_CRITIC] Empathy score: {empathy_score:.2f}")

    # Return only changed fields to prevent concurrent state write conflicts
    new_state = {
        "clinical_score": clinical_score,
        "empathy_score": empathy_score,
        "scratchpad": scratchpad_delta,
        "scratchpad_entries": new_entries,
        "messages": [AIMessage(content=f"Clinical analysis complete. Score: {clinical_score:.2f}")]
    }
    logger.info(f"OUTPUT: Clinical critic state delta: {new_state}")
    return new_state

# --- BEGIN EXPLANATORY COMMENTS ---
# This code receives the current content and context ("state") of a CBT exercise, including what the user wanted and the latest draft.
# It composes a prompt (which might add supervisor follow-ups) and sends this info to a language model, asking for a clinical review.
# The model must reply in JSON, grading the clinical quality, empathy, and describing any strengths or problems in detail.
# The code then parses this JSON. If the response is invalid (not JSON), it logs a parsing error.
# If valid, it separates strengths (good features) and issues (problems), and creates structured entries for each, including type, confidence, etc.
# It bundles these findings into a return object, along with updated clinical/empathy scores, and a summary message.
# The resulting output is a comprehensive, structured review of the CBT draft (grades + notes) for downstream use or improvement.
# --- END EXPLANATORY COMMENTS ---