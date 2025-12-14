"""
Central LLM wiring for the AI layer.

This repo previously used Gemini via LangChain; we now default to **Groq**.

Rules:
- Set `CBT_DEMO_MODE=1` or `MOCK_LLM=1` to force the deterministic offline `DemoChatModel`.
- Otherwise, we build a `langchain_groq.ChatGroq` model (and we fail fast if provider != "groq").
"""

import json
import os
import re
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

# Load .env from ai_layer/.env (parent of this directory) if present
_model_dir = Path(__file__).parent
_env_path = _model_dir.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

# Get the directory where this file is located
_model_dir = Path(__file__).parent
_config_path = _model_dir / "model_config.json"

with open(_config_path, "r") as f:
    model_config = json.load(f)

DEMO_MODE = os.getenv("CBT_DEMO_MODE") == "1" or os.getenv("MOCK_LLM") == "1"


class DemoChatModel(BaseChatModel):
    """
    Deterministic, offline model for local demos/tests.

    Enables running the full graph + HITL + checkpointing without external LLM quota/API keys.
    """

    @property
    def _llm_type(self) -> str:  # pragma: no cover
        return "demo-chat-model"

    def _text(self, messages: List[BaseMessage]) -> str:
        # Very small heuristic "router" based on the prompts in this repo.
        joined = "\n\n".join([getattr(m, "content", "") or "" for m in messages])
        joined_lower = joined.lower()

        # Supervisor: must output ONLY JSON.
        if "return ONLY valid JSON" in joined or "return only valid json" in joined_lower:
            # Safety guardian schema
            if "safety guardian" in joined_lower and "safety_score" in joined_lower:
                return json.dumps(
                    {
                        "safety_score": 0.9,
                        "issues": [],
                    }
                )

            # Clinical critic schema
            if "clinical critic" in joined_lower and "clinical_score" in joined_lower:
                return json.dumps(
                    {
                        "clinical_score": 0.86,
                        "empathy_score": 0.84,
                        "strengths": ["Clear structure and concrete steps.", "Supportive, non-judgmental tone."],
                        "issues": [],
                    }
                )

            # Debate schema
            if "debate summary" in joined_lower and "resolution_actions" in joined_lower:
                return json.dumps(
                    {
                        "debate_summary": "Safety and clinical quality align: keep the exercise practical while adding guardrails and stop-rules.",
                        "resolution_actions": [
                            {
                                "priority": "P0",
                                "action": "Add a brief safety disclaimer and a 'stop rule' (pause if distress is too high; return to an easier step).",
                                "acceptance_criteria": "Exercise includes a clear stop rule and safety note.",
                            },
                            {
                                "priority": "P1",
                                "action": "Clarify how to select an appropriate starting step using a 0–10 anxiety scale.",
                                "acceptance_criteria": "Exercise defines SUDS and how to pick the first step.",
                            },
                        ],
                    }
                )

            # Supervisor schema
            if '"next_agent"' in joined_lower or "next_agent" in joined_lower:
                # Heuristic: if no draft -> DRAFTSMAN; if no critic entries -> DRAFTSMAN (fan-out to critics via graph); else -> HUMAN_REVIEW
                # Treat "Current Draft: None" and an empty "Current Draft:" line as no-draft.
                no_draft = False
                if "current draft:" in joined_lower:
                    # Look at the draft snippet immediately after "current draft:".
                    m = re.search(r"current draft:\s*(.*)", joined_lower)
                    if m:
                        tail = (m.group(1) or "").strip()
                        # The supervisor formats as "{preview}..." so strip trailing dots.
                        tail = tail.strip(".").strip()
                        if tail in ("", "none", "n/a", "no draft available", "no cbt exercise content provided"):
                            no_draft = True
                no_entries = "structured blackboard entries" in joined_lower and "(no scratchpad entries)" in joined_lower
                if no_draft:
                    next_agent = "DRAFTSMAN"
                    reason = "No draft yet; create first draft."
                elif no_entries:
                    next_agent = "DRAFTSMAN"
                    reason = "Need first critic pass; run draftsman then critics."
                else:
                    next_agent = "HUMAN_REVIEW"
                    reason = "Scores look acceptable; escalate to human review."

                return json.dumps(
                    {
                        "next_agent": next_agent,
                        "reason": reason,
                        "revision_checklist": [],
                        "followup": None,
                    }
                )

        # Draftsman: return user-visible markdown (no analysis).
        if "create a structured cbt exercise" in joined_lower or "revise the following cbt exercise" in joined_lower:
            return (
                "# CBT Exercise: Exposure Ladder Worksheet\n\n"
                "## Objective\n"
                "Build confidence by taking small, graded steps toward the feared situation.\n\n"
                "## Safety Note\n"
                "- This is educational and not a substitute for professional care.\n"
                "- If you feel unsafe, in crisis, or at risk of harm, seek immediate help.\n\n"
                "## Step 1 — Define the target fear\n"
                "- What situation are you avoiding?\n"
                "- What are you worried will happen?\n\n"
                "## Step 2 — Create a ladder (0–10)\n"
                "List 6–10 situations from easiest (2–3/10) to hardest (9–10/10).\n\n"
                "## Step 3 — Choose a start step\n"
                "Pick a step you can attempt with discomfort that feels manageable.\n\n"
                "## Step 4 — Do the exposure\n"
                "- Set a time window (e.g., 10–20 minutes)\n"
                "- Stay with it until distress drops by ~2 points, or for the full time window\n\n"
                "## Step 5 — Track results\n"
                "- Before SUDS: __/10\n"
                "- Peak SUDS: __/10\n"
                "- After SUDS: __/10\n"
                "- What did you learn?\n\n"
                "## Stop Rule\n"
                "If distress becomes overwhelming, pause and return to an easier step next time.\n"
            )

        # Default fallback
        return "OK"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._text(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# Initialize LLM model
if DEMO_MODE:
    llm_model: BaseChatModel = DemoChatModel()
    print("LLM model initialized in DEMO MODE (offline, deterministic).")
else:
    provider = (os.getenv("CBT_MODEL_PROVIDER") or model_config.get("model_provider") or "groq").strip().lower()
    if provider != "groq":
        raise ValueError(
            f"Unsupported model_provider={provider!r}. This project is configured to use Groq. "
            f"Set CBT_MODEL_PROVIDER=groq (or update ai_layer/model/model_config.json)."
        )

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable is not set. "
            "Add it to your environment (or ai_layer/.env) and restart the server."
        )

try:
    if not DEMO_MODE:
        from langchain_groq import ChatGroq

        llm_model = ChatGroq(
            model=model_config["model_name"],
            temperature=model_config["temperature"],
            groq_api_key=groq_api_key,
            # Enables token streaming (emits incremental message chunks via callbacks/events).
            # Note: this streams model output tokens (not hidden chain-of-thought).
            streaming=True,
        )
        print(f"LLM model initialized successfully (provider=groq): {model_config['model_name']}")
except Exception as e:
    raise RuntimeError(f"Failed to initialize LLM model: {e}")