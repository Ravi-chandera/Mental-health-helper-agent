from ai_layer.model.model_definition import llm_model
from ai_layer.agents.prompts import Prompt
from ai_layer.state_definitions import AgentState
from ai_layer.agents.blackboard import format_entries_for_context, format_checklist
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from ai_layer.utils.app_logger import get_logger



def draftsman_node(state: AgentState) -> AgentState:
    """Draftsman creates or revises CBT exercises."""
    logger = get_logger(__name__, chat_id=state.get('query_id'))
    logger.info(f"INPUT: State at drafter node: {state}")
    logger.info(f"{'Revising' if state.get('current_draft') else 'Creating'} exercise...")
    
    # Build prompt
    if state.get('current_draft'):
        # Revision mode
        entries_view = format_entries_for_context(
            state.get("scratchpad_entries", []),
            limit=25,
            chat_id=state.get("query_id"),
        )
        checklist_view = format_checklist(state.get("revision_checklist", []), chat_id=state.get("query_id"))
        prompt = f"""Revise the following CBT exercise based on the structured blackboard entries and the supervisor checklist.

                Original Request: {state['user_request']}

                Current Draft (Version {state.get('draft_version', 1)}):
                {state['current_draft']}

                Supervisor Revision Checklist (treat these as acceptance tests):
                {checklist_view}

                Structured Critic Notes (blackboard entries):
                {entries_view}

                Please revise the exercise addressing ALL checklist items while maintaining CBT best practices.
                Return a complete, ready-to-use CBT exercise (no analysis)."""
    else:
        # Creation mode
        prompt = f"""Create a structured CBT exercise based on this user request:

                User Request: {state['user_request']}

                Create a complete, evidence-based CBT exercise with:
                1. Clear Title
                2. Objective
                3. Step-by-step instructions
                4. Rationale (why this helps)
                5. Safety considerations

                Make it actionable, measurable, and clinically sound."""
    
    logger.info(f"Drafter Dynamic Input: {prompt}")
    messages = [
        SystemMessage(content=Prompt.DRAFTSMAN_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    
    logger.info(f"Drafter Messages: {messages}")
    response = llm_model.invoke(
        messages,
        config={"run_name": "agent.draftsman", "tags": ["agent:draftsman"]},
    )
    logger.info(f"Drafter Response: {response}")
    new_draft = response.content
    
    # Update state
    new_version = state.get('draft_version', 0) + 1
    draft_history = state.get('draft_history', [])
    if state.get('current_draft'):
        draft_history.append(state['current_draft'])
    
    # Return only the fields that changed to avoid concurrent write conflicts
    return {
        "current_draft": new_draft,
        "draft_version": new_version,
        "draft_history": draft_history,
        "iteration_count": state.get('iteration_count', 0) + 1,
        # Legacy scratchpad: return DELTA only (safe for operator.add fan-in).
        "scratchpad": f"\n[DRAFTSMAN] Created draft version {new_version}",
        "messages": [AIMessage(content=f"Draft version {new_version} created")]
    }
