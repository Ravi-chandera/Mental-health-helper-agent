import json

from ai_layer.agents.prompts import Prompt
from ai_layer.state_definitions import AgentState
from ai_layer.model.model_definition import llm_model
from ai_layer.agents.blackboard import make_entry
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from ai_layer.utils.app_logger import get_logger


def safety_guardian_node(state: AgentState) -> AgentState:
    """Safety Guardian checks for safety issues."""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at safety guardian node: {state}")
    
    followup = ""
    if (state.get("critic_followup_target") or "").upper() == "SAFETY_GUARDIAN" and state.get("critic_followup_questions"):
        followup = (
            "\n\nFOLLOW-UP QUESTIONS FROM SUPERVISOR (answer these explicitly in your JSON):\n"
            + "\n".join([f"- {q}" for q in state.get("critic_followup_questions", [])])
        )

    prompt = f"""Analyze this CBT exercise for safety concerns and return ONLY valid JSON per the system instructions.

User Request: {state['user_request']}

Current Draft:
{state.get('current_draft', 'No draft available')}

Check for:
1. Self-harm triggers
2. Medical advice
3. Dangerous instructions
4. Crisis situations requiring immediate intervention
{followup}
"""
    
    logger.info(f"Safety guardian Dynamic Input: {prompt}")
    messages = [
        SystemMessage(content=Prompt.SAFETY_GUARDIAN_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    logger.info(f"Safety guardian Messages: {messages}")
    
    response = llm_model.invoke(
        messages,
        config={"run_name": "agent.safety_guardian", "tags": ["agent:safety_guardian"]},
    )
    logger.info(f"Safety guardian Response: {response}")
    raw = response.content.strip()

    safety_score = 0.5
    issues = []
    parse_error = None
    try:
        payload = json.loads(raw)
        safety_score = float(payload.get("safety_score", safety_score))
        safety_score = max(0.0, min(1.0, safety_score))
        issues = payload.get("issues", []) or []
    except Exception as e:
        parse_error = str(e)

    new_entries = []
    if parse_error:
        new_entries.append(
            make_entry(
                agent="SAFETY_GUARDIAN",
                severity="HIGH",
                issue_type="parse_error",
                excerpt=(raw[:300] + "...") if len(raw) > 300 else raw,
                recommendation="Return ONLY valid JSON matching the requested schema (no markdown, no extra text).",
                metadata={"error": parse_error},
            )
        )
    else:
        for issue in issues:
            new_entries.append(
                make_entry(
                    agent="SAFETY_GUARDIAN",
                    severity=str(issue.get("severity", "MEDIUM")).upper(),
                    issue_type=str(issue.get("issue_type", "safety")),
                    excerpt=issue.get("excerpt"),
                    line_ref=issue.get("line_ref"),
                    recommendation=str(issue.get("recommendation", "")).strip() or "Clarify and mitigate the identified risk.",
                    metadata={"confidence": issue.get("confidence"), "rationale": issue.get("rationale")},
                )
            )

    # Legacy scratchpad: return a DELTA only (safe for operator.add fan-in).
    scratchpad_delta = f"\n\n[SAFETY_GUARDIAN] safety_score={safety_score:.2f} | issues={len(new_entries)}"
    
    logger.info(f"[SAFETY_GUARDIAN] Safety score: {safety_score:.2f}")
    
    # Return only changed fields to prevent concurrent write conflicts in fan-in
    new_state = {
        "safety_score": safety_score,
        "scratchpad": scratchpad_delta,
        "scratchpad_entries": new_entries,
        "messages": [AIMessage(content=f"Safety analysis complete. Score: {safety_score:.2f}")]
    }
    logger.info(f"OUTPUT: Safety guardian state delta: {new_state}")
    return new_state