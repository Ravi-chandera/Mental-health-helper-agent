# Frontend Layer (React/Vite SPA)

## Role
- Single-page chat UI for drafting/reviewing CBT exercises.
- Streams ndjson from FastAPI, renders agent progress, and drives accept/edit loops.
- Persists a per-user id in `localStorage` (`cbt-user-id`) to keep chat ownership consistent.

## Structure
- `frontend/src/App.jsx` — main app, stateful chat UI, streaming/parsing, accept/edit flows.
- `frontend/src/main.jsx` — bootstraps React 18 root.
- `frontend/src/styles.css` — layout/visuals.
- Vite toolchain via `package.json` and `vite.config.js`.

## Data & interactions
- Load chats: `GET /api/chats` → populate sidebar; switching calls `/api/chats/{id}` + `/api/chats/{id}/state`.
- Send: `handleSend` posts `{message, draft?, chat_id, thread_id, user_id, action, parent_message_id?}` to `/api/chat`; opens a streaming reader.
- Stream handling: ndjson chunks set `activeAgent` and update the in-flight assistant message; interrupts write a review card and stash the draft for editing.
- Accept/edit: buttons hit `/api/chats/{id}/accept` or `/api/chats/{id}/edit`, then resume via `/api/chat` with `action="edit"`.
- Draft editing: toggles composer into multiline editor; reuses `handleSend` for the replay.

## Context reuse (frontend view)
- New sends in an existing chat generate a fresh `thread-{uuid}`; prior messages are displayed but not injected into the graph state.
- Edit flows reuse the provided `thread_id` to resume the checkpoint; acceptance marks completion.

## Design notes
- **React + hooks** keep surface small; no extra state library.
- **Fetch streaming + ndjson** keeps backend simple and serverless-friendly.
- **Optimistic UI** writes user messages immediately; assistant stream mutates the same message entry.
- **Markdown rendering** only for assistant drafts; user messages stay plain text.

## Edge handling
- No `response.body` → show “Streaming not supported...” and stop.
- Network/stream errors emit a terminal assistant message and clear streaming state.
- Chat switching is disabled while streaming to avoid orphaned streams.
- Interrupt halts the stream until user accepts or edits.

