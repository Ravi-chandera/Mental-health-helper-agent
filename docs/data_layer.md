# Data & Persistence Layer

## What lives where
- `data/chat_app.db` (`CHAT_DB_PATH`): user-visible chats/messages.
- `data/foundry.db` (`AGENT_DB_PATH`): LangGraph checkpoints keyed by `thread_id`.

## Chat database (`backend/database.py`)
- Tables: `chats(id, title, created_at, updated_at)`; `messages(id, chat_id, thread_id, role, content, agent_name, message_type, created_at, iteration_count, is_accepted, parent_message_id, draft_version)`.
- Indices on `chat_id` and `created_at`; lightweight migrations add missing columns if the DB already exists.
- CRUD helpers for create/list/get, append messages, accept messages, fetch last/last-accepted, and delete chats. `thread_id`/`parent_message_id` track runs and edit chains.

## Checkpoint database (`ai_layer/utils/checkpointers_sqlite_config.py`)
- `langgraph.checkpoint.sqlite.SqliteSaver` with `check_same_thread=False`.
- State keyed by `configurable.thread_id`; stores full graph values (draft, scores, routing flags, history).
- Data directory is auto-created on first use.

## Flow between DBs
- Chat DB = history the user sees; checkpoint DB = in-flight LangGraph state.
- Accept/Edit updates both: chat DB for the artifact, checkpoint DB for flags (`human_approved`, `next_agent`).
- New sends start fresh state; edits reuse the checkpoint for the specified thread.

## Considerations
- SQLite locks under concurrency; enable WAL if you expect load.
- No encryption at rest; add it if handling sensitive data.
- Backup `data/` to capture both history and checkpoints.
- Drafts stored verbatim; prune/compact if size grows.

