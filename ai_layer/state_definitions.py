from typing import Annotated, Optional, TypedDict
import operator
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ScratchpadEntry(TypedDict, total=False):
    agent: str  # e.g., "SAFETY_GUARDIAN", "CLINICAL_CRITIC", "SUPERVISOR"
    severity: str  # "LOW" | "MEDIUM" | "HIGH"
    issue_type: str  # e.g., "safety", "clinical", "tone", "structure", "disagreement", "followup"
    excerpt: str  # short quoted excerpt or section reference
    line_ref: str  # e.g., "Steps/Step 3" or "Paragraph 2"
    recommendation: str  # concrete change request
    timestamp: str  # ISO format
    metadata: dict  # optional misc data


class RevisionChecklistItem(TypedDict, total=False):
    id: str
    priority: str  # "P0" | "P1" | "P2"
    action: str
    acceptance_criteria: str
    source_agents: list[str]


class AgentState(TypedDict):
    """Shared state for all agents"""

    user_request: str  # Original user request
    current_draft: str  # Current version of the CBT exercise
    draft_version: int  # Version number (1, 2, 3...)
    
    # Agent communication scratchpad (legacy string). IMPORTANT: nodes must return DELTAS only.
    scratchpad: Annotated[str, operator.add]

    # Structured blackboard (preferred): fan-in merge concatenates per-node deltas safely.
    scratchpad_entries: Annotated[list[ScratchpadEntry], operator.add]

    # Supervisor-produced revision plan/checklist for the draftsman.
    revision_checklist: list[RevisionChecklistItem]

    # Optional follow-up loop (debate): supervisor can ask one critic targeted questions.
    critic_followup_target: Optional[str]  # "SAFETY_GUARDIAN" | "CLINICAL_CRITIC"
    critic_followup_questions: list[str]
    
    # Metadata & scores
    safety_score: float  # 0.0 to 1.0
    clinical_score: float  # 0.0 to 1.0
    empathy_score: Optional[float]  # 0.0 to 1.0 - Empathy and tone metric
    
    # Iteration count
    iteration_count: int

    # Hard-stop guards (prevent infinite loops)
    max_iterations: int  # Max allowed drafting iterations before escalating to human
    
    # Draft history
    draft_history: list[str]  # Previous versions of drafts

    # Critique bookkeeping (prevents repeated critic fanout on same draft version)
    last_critic_draft_version: int  # draft_version last sent through critics_aggregate

    # Debate loop (explicit internal disagreement resolution)
    needs_debate: bool  # Set by aggregator when critics disagree materially
    debate_round: int  # Number of debate rounds completed
    max_debate_rounds: int  # Cap debate rounds to avoid infinite internal loops
    debate_summary: str  # Latest debate summary (human-readable)
    
    # Routing state and completion flag
    next_agent: str  # Which agent should act next
    is_complete: bool  # Whether the process is finished
    
    # Human-in-the-loop fields
    human_approved: bool  # Whether human approved the draft
    human_feedback: str  # Human's feedback/comments

    # Optional: supervisor can explicitly allow HUMAN_REVIEW even without a CBT draft
    # (used for out-of-scope gating / triage).
    allow_human_review_without_draft: Optional[bool]
    
    # Query tracking (for history requirement)
    query_id: Optional[str]  # Unique identifier for this query/session
    created_at: Optional[str]  # Timestamp when query was initiated (ISO format)
    completed_at: Optional[str]  # Timestamp when completed (ISO format)

    # Messages for LLM context
    messages: Annotated[list[BaseMessage], add_messages]
