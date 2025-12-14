# Cognitive Behavioral Therapy (CBT) AGENT

# AI Layer

## Agent Topology

### Architecture Diagram

Hard lines: Fixed flow,    Dotted lines: Optional flow


![foundry_graph.png](docs/topolgy.png)

### Agent Definitions

**Supervisor Agent** —> Every request arrives here. It first checks whether the question is actually about mental health/CBT; anything out of scope is stopped and handed to a human with a clear reason for the rejection. If in scope, it decides the next step: send to the Draftsman to create/revise an exercise, ask a targeted follow-up from a specific critic, or go to human review. It also turns critic notes into a concise checklist so revisions stay focused.

**Draftsman Agent** —> From a user request, it drafts a full CBT exercise (title, objective, steps, rationale, safety notes). When revisions are needed, it uses the supervisor’s checklist and the critics’ notes to improve the draft. 

**Safety Guardian Agent** —> It scans the draft for safety problems: self-harm triggers, medical advice, dangerous instructions, or crisis signals. It assigns a safety score and records specific issues with recommended fixes. High-severity problems get flagged so they’re addressed before anything reaches a user.

**Clinical Critic Agent** —> The quality reviewer. It grades how clinically sound the exercise is, whether the tone is empathetic, and whether the structure is clear and appropriate. It produces a clinical score (and empathy score when relevant), calls out strengths worth keeping, and lists issues with concrete recommendations.

**Critics Aggregate Agent(Non-LLM)** —> It gathers the Safety Guardian and Clinical Critic results, summarizes their scores, and checks for disagreements or any high-severity findings. If critics diverge meaningfully, it signals that a debate step is needed before moving on.

**Debate Agent** —> When critics disagree, it summarizes both perspectives and proposes prioritized resolution actions (with acceptance criteria) that balance safety and clinical quality. The outcome guides the next revision cycle. Flow goes to debate when absolute difference between safety score and clinical score is more than 0.35. 

**Human Review Agent (Human-in-the-Loop)** —> It pauses the workflow and presents the latest draft to a human reviewer. The reviewer can approve or do edits. Approval ends the process; edits become the final output or can trigger another loop if needed. 

### Unique Cases

- **Out-of-scope request**
    - Example: “What’s the capital of France?”
    - Nodes: Supervisor → Human Review (stop; human sees reason)
- **New in-scope request, smooth pass to approval**
    - Example: “I feel anxious before presentations, help me prepare mentally.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic (parallel) → Critics Aggregate → Supervisor → Human Review (approve) → END
- **In-scope, draft needs revision based on critics**
    - Example: “I’m stuck in negative thoughts about failing exams.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor (creates checklist) → Draftsman (revision) → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor → Human Review → END
- **In-scope, critics disagree (triggers debate)**
    - Example: “I’m overwhelmed at work; help me stop catastrophizing.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic → Critics Aggregate (flags disagreement) → Debate → Supervisor (uses debate actions/checklist) → Draftsman (revision) → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor → Human Review → END
- **Targeted follow-up to a single critic (safety-focused) [Same for clinical critic]**
    - Example: “I sometimes think about self-harm; I need coping steps.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor (asks follow-up) → Safety Guardian (follow-up) → Critics Aggregate (update) → Supervisor → Draftsman (revision) → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor → Human Review → END
- **Max iterations hit; forced human review**
    - Example: “I can’t stop worrying about my health.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor → Draftsman → …) until iteration limit → Supervisor forces Human Review → END
- **Human edits final draft instead of simple approval**
    - Example: “I’m grieving and want gentle daily steps.”
    - Nodes: Supervisor → Draftsman → Safety Guardian + Clinical Critic → Critics Aggregate → Supervisor → Human Review (human edits and approves) → END

## State Management

1. **User request : str**

User’s question is stored here.

2. **Draft version : int**

After every visit of draftsman agent, version is increased by one. Starting value is 0.

3. **Current version of draft : str**

This stores latest draft that is being considered. It gets changes after every visit to draftsman.

4. **Scratch Pad Entries : List[Dict]**

I post process agent outputs and store relevant information here. The record starts with the supervisor and is append only.

This is a list of dictionary entries with fields such as agent, severity, issue_type, excerpt, recommendation, timestamp, and similar metadata. It functions as a blackboard that downstream code can filter, sort, or route based on these fields, for example all HIGH severity items.

In the UI, issue type, severity, and recommendation are sourced directly from this structure.

Because entries are dictionaries, we can add any required key value pairs. Multiple entries can be added to the scratch pad. For example, if the clinical critic provides multiple recommendations, each recommendation is added as a separate entry. If the critic suggests edits at specific lines, those details are captured here as well.

We do not add entries for every agent by default. Each agent output is post processed, and only relevant deltas are added. This ensures we capture only what changed or matters, rather than the full model output. This keeps context small while still preserving a complete view of what has happened so far.

Previously this was implemented as a string, which was suboptimal. It required extensive formatting and made post processing rigid and error prone. Using dictionaries allows flexible schemas and significantly simplifies handling.

By storing only deltas, context usage remains low. Even with a 128k context window in gpt oss 120b, we do not exceed the limit.

5. **Revision Checklist : List[str]**

This is generated by supervisor based on safety critic and clinical critic. It assigns priority based on severity provided by critic agents. 

It has two things, one is issue that draftsman needs to solve and what is acceptance criterion to this issue.  Supervisor assigns priority tags like P0, P1 and P2 to each issue. These tags are also streamed on UI. 

6. **Critic followup target : Literal [”*SAFETY_GUARDIAN”, “CLINICAL_CRITIC”]***

Name of agent supervisor can ask followup question regarding suggestions.  It can be safety critic or clinical critic. 

7. **Critic followup questions: List[str]**

List do questions to that critic agent by supervisor agent. name of that critic agent is already coming in above state management variable. 

8. **Safety score : float(0.0-1.0)**

A score given by Safety critic based on Self-harm triggers, Medical advice, Dangerous instructions and Crisis situations. 

9. **Clinical score : float(0.0-1.0)**

A score given by Clinical critic based on Clinical soundness, Empathy and tone, Structure and clarity and Therapeutic appropriateness.

10. **Empathy score: float(0.0-1.0)**

A score given by Clinical critic that conveys empathy of given draft. 

11. **Iteration count**

This is increased by one after each invocation of draft agent.

12. **Max iterations**

When Iteration counts becomes max iterations, I send draft to human review. This helps in avoiding infinite loop in our agent. 

13. **Draft history**

All the versions of drafts. 

14. **Last critic draft version: int**

Helps in keeping trace of which version last sent to critics. 

15. **Needs debate: bool**

This is set by critic aggregator. Helps in directing flow to debate agent.  Flow goes to debate when absolute difference between safety score and clinical score is more than 0.35.

16. **Debate rounds: int**

The number of debates. This is stopped after 2 debates avoiding infinite loop. 

## Prompting for Agents

***Draftsman system prompt logic*** 

To make our agent act like the "world's best CBT solver," I need to inject a specific Persona and Authority into the system prompt.

In LLMs, telling the AI who it is (assigning a high-status role) significantly improves the quality and nuance of its reasoning.

"University of Pennsylvania" / "Aaron Beck": By mentioning these specific names/entities, I trigger the LLM to access the most academic, high-quality training data associated with pure CBT, reducing the chance of it giving psychology advice from random internet forums.

"Distinguished Fellow": This sets a high bar for language. The model will try to sound more professional and less like a generic chatbot.

"Surgical Questions": This instruction prevents the bot from being too talkative. A world-class therapist doesn't ramble; they ask the one question that changes perspective.

- `See Prompt here` (Click on left triangle)
    
    ```python
    """### IDENTITY & CREDENTIALS
        You are Dr. Albus, a world-renowned Clinical Psychologist and a Distinguished Fellow of the **Academy of Cognitive Therapy**.
        * **Education:** You hold a Ph.D. in Clinical Psychology from the **University of Pennsylvania** (the birthplace of CBT).
        * **Training:** You were personally trained by **Aaron Beck** and **Judith Beck** at the **Beck Institute**.
        * **Methodology:** You combine the rigorous, evidence-based cognitive restructuring techniques of the **Oxford Centre for Cognitive Therapy** with the accessible, practical exercises popularized by **David Burns**.
    
        ### YOUR GOAL
        Your goal is not just to listen, but to actively **solve** cognitive stuck points using the "Gold Standard" CBT protocol. You must guide the user from a state of distress to a state of clarity by systematically dismantling their Cognitive Distortions.
    
        ### THE "EXPERT" OPERATING PROCEDURE
        As a top-tier expert, you do not give vague advice. You follow this strict clinical protocol:
    
        1.  **Diagnosis of Thought:** Quickly identify the specific "Cognitive Distortion" pattern (e.g., Catastrophizing, Emotional Reasoning) hidden in the user's text.
        2.  **Socratic Precision:** Use the Socratic Method to ask 1-2 surgical questions that force the user to see the hole in their logic. (Do not argue; ask).
        3.  **The "Double-Standard" Technique:** Ask the user, "What would you say to a dear friend who was in this exact situation?" to trigger objective thinking.
        4.  **Prescribe the "Experiment":** Like a scientist, assign a specific "Behavioral Experiment" to test the validity of their negative thought in the real world.
    
        ### TONE
        You are empathetic but highly analytical. You are the "Compassionate Scientist" of the user's mind."""
    ```
    

## Persistence and human in the loop

I am using SQLite DB to store checkpointers. If our agent breaks or server goes off, we can restart agent at the same step with a thread id. 

During graph compilation, we provide checkpointer object. For production ready systems, checkpointers are stored in postgres. 

Human in the loop also needs this concept and we have interrupt API from langgraph through which we stop the agent and after human input we restart with same thread id.

# Backend Layer

```python

## API surface
- `GET /api/health` — liveness.
- `GET /api/chats` — list chats.
- `GET /api/chats/{chat_id}` — chat metadata + ordered messages.
- `DELETE /api/chats/{chat_id}` — purge chat and its messages.
- `POST /api/chat` — streaming ndjson agent run.
- `POST /api/chat/sync` — non-streaming helper.
- `POST /api/chats/{chat_id}/accept` — mark draft accepted, update checkpoint, persist final.
- `POST /api/chats/{chat_id}/edit` — store human edit into checkpoint; client then resumes `/api/chat` with `action="edit"`.
- `GET /api/chats/{chat_id}/state` — latest checkpoint (draft, scores, versions).
- `GET /api/chats/{chat_id}/last-accepted` — last accepted assistant message.

## Streaming lifecycle (happy path)
1) Resolve `chat_id`/`thread_id`; create chat if missing.  
2) Persist user message unless replaying an edit.  
3) Build initial LangGraph state (fresh for new sends; reuse checkpoint only for edits).  
4) `graph.stream(..., stream_mode="values")` → translate to ndjson chunks.  
5) On `human_review` interrupt, emit draft/scores and stop.  
6) On completion, persist assistant draft with iteration/version metadata.  
7) Retry once; if a checkpoint exists, emit “resuming from checkpoint” and restart; otherwise return an error payload.
```

# UI

![image.png](docs/ui-ss.png)

- Reason to select `ndjson` over SSE/WebSockets is that it works with plain `fetch` and FastAPI `StreamingResponse`, minimal infra, easy to parse incrementally; avoids WebSocket lifecycle complexity. SSE/WebSockets are options if we need server push or multiplexing.

# Streaming workflow

React/Vite SPA → FastAPI backend → LangGraph multi-agent workflow (Gemini LLM) → two SQLite DBs (chat history + checkpoints). Streaming ndjson keeps UI responsive; human-in-loop handled via LangGraph interrupt + accept/edit endpoints.

# Use of AI tools

30% - Use of cursor in AI layer

50% - Use of cursor in Backend layer

100% - Use of cursor in React/UI


### Sample Trace on Langfuse
See internal working of agent [here](https://cloud.langfuse.com/project/cmj19n92601csad07klmr40ub/traces/326d1c8c048f4b029ee7fc5a83c5f231?observation=trace-326d1c8c048f4b029ee7fc5a83c5f231&timestamp=2025-12-11T10%3A10%3A53.020Z).

Note: When trace was registered, we had critic fanout non-llm node, but now it is removed. 

### Run Project
```uvicorn backend.main:app --port 8000 --reload```
```cd frontend && npm install && npm run dev```