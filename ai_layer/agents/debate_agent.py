import json
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ai_layer.agents.blackboard import format_entries_for_context, make_entry
from ai_layer.agents.prompts import Prompt
from ai_layer.model.model_definition import llm_model
from ai_layer.state_definitions import AgentState
from ai_layer.utils.app_logger import get_logger


def debate_node(state: AgentState) -> AgentState:
    """
    Explicit internal debate step when critics disagree.

    Goal: turn disagreement into concrete, prioritized resolution actions
    without involving the human yet.
    """
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at debate node: {state}")

    entries_view = format_entries_for_context(
        state.get("scratchpad_entries", []),
        limit=30,
        chat_id=state.get("query_id"),
    )
    safety_score = state.get("safety_score", 0.0)
    clinical_score = state.get("clinical_score", 0.0)
    empathy_score = state.get("empathy_score")
    empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "Not assessed"

    prompt = f"""We have a CBT draft that was reviewed by parallel critics and they disagree.

User Request: {state.get("user_request", "")}

Current Draft:
{state.get("current_draft", "")}

Scores:
- safety_score: {safety_score:.2f}
- clinical_score: {clinical_score:.2f}
- empathy_score: {empathy_str}

Structured Critic Notes (blackboard entries):
{entries_view}

Task:
1) Write a short "debate summary" that fairly represents both sides (safety vs clinical quality).
2) Propose 3-7 prioritized resolution actions that reconcile safety + clinical quality.

Return ONLY valid JSON:
{{
  "debate_summary": "string",
  "resolution_actions": [
    {{
      "priority": "P0|P1|P2",
      "action": "what to change",
      "acceptance_criteria": "how we know it is resolved"
    }}
  ]
}}
"""

    logger.info(f"Debate Dynamic Input: {prompt}")
    messages = [
        SystemMessage(content=Prompt.DEBATE_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]
    logger.info(f"Debate Messages: {messages}")
    response = llm_model.invoke(
        messages,
        config={"run_name": "agent.debate", "tags": ["agent:debate"]},
    )
    logger.info(f"Debate Response: {response}")
    raw = (response.content or "").strip()

    debate_summary = ""
    actions = []
    parse_error = None
    try:
        payload = json.loads(raw)
        debate_summary = str(payload.get("debate_summary", "")).strip()
        actions = payload.get("resolution_actions", []) or []
    except Exception as e:
        parse_error = str(e)

    new_entries = []
    if parse_error:
        new_entries.append(
            make_entry(
                agent="DEBATE",
                severity="HIGH",
                issue_type="parse_error",
                excerpt=(raw[:300] + "...") if len(raw) > 300 else raw,
                recommendation="Return ONLY valid JSON with debate_summary and resolution_actions.",
                metadata={"error": parse_error},
            )
        )
        debate_summary = "(debate failed to parse; see blackboard entry)"
    else:
        if debate_summary:
            new_entries.append(
                make_entry(
                    agent="DEBATE",
                    severity="LOW",
                    issue_type="debate_summary",
                    recommendation=debate_summary,
                )
            )
        for a in actions:
            prio = str(a.get("priority", "P1")).strip().upper()
            action = str(a.get("action", "")).strip()
            ac = str(a.get("acceptance_criteria", "")).strip()
            if action:
                new_entries.append(
                    make_entry(
                        agent="DEBATE",
                        severity="MEDIUM" if prio == "P1" else ("HIGH" if prio == "P0" else "LOW"),
                        issue_type="resolution_action",
                        recommendation=f"[{prio}] {action}" + (f" | acceptance: {ac}" if ac else ""),
                        metadata={"priority": prio, "acceptance_criteria": ac},
                    )
                )

    scratchpad_delta = f"\n\n[DEBATE] debate_round={state.get('debate_round', 0) + 1} actions={len(actions) if isinstance(actions, list) else 0}"

    new_state = {
        "scratchpad": scratchpad_delta,
        "scratchpad_entries": new_entries,
        "needs_debate": False,
        "debate_round": state.get("debate_round", 0) + 1,
        "debate_summary": debate_summary,
        "next_agent": "SUPERVISOR",
        "messages": [AIMessage(content="Debate complete; routed back to supervisor")],
    }
    logger.info(f"OUTPUT: Debate state delta: {new_state}")
    return new_state


