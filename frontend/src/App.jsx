import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

const API_URL = "/api/chat";
const CHATS_API_URL = "/api/chats";
const CHAT_STATE_API_URL = (chatId) => `/api/chats/${chatId}/state`;
const CHAT_ACCEPT_API_URL = (chatId) => `/api/chats/${chatId}/accept`;
const CHAT_EDIT_API_URL = (chatId) => `/api/chats/${chatId}/edit`;

function App() {
  const [prompt, setPrompt] = useState("");
  const [chats, setChats] = useState([]);
  const [currentChatId, setCurrentChatId] = useState(null);
  const [userId, setUserId] = useState(() => localStorage.getItem("cbt-user-id"));
  const [isStreaming, setIsStreaming] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [editContent, setEditContent] = useState("");
  const [editParentId, setEditParentId] = useState(null);
  const [editThreadId, setEditThreadId] = useState(null);
  const [activeAgent, setActiveAgent] = useState(null);
  const [isSidebarVisible, setIsSidebarVisible] = useState(true);
  const [isInspectorVisible, setIsInspectorVisible] = useState(true);
  const streamRef = useRef({ chatId: null, messageId: null, threadId: null });

  // Initialize user id once and then load chats
  useEffect(() => {
    if (!userId) {
      const generated =
        (window.crypto?.randomUUID?.() ? window.crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`) ||
        `${Date.now()}-${Math.random().toString(16).slice(2)}`;
      localStorage.setItem("cbt-user-id", generated);
      setUserId(generated);
    }
  }, [userId]);

  // Load chats after userId is available
  useEffect(() => {
    if (!userId) return;
    loadChats();
  }, [userId]);

  const buildChatId = useCallback(() => {
    const userPart = (userId || "anon").slice(0, 12);
    return `chat-${userPart}-${Date.now()}`;
  }, [userId]);

  const loadChats = async () => {
    try {
      const response = await fetch(CHATS_API_URL);
      const data = await response.json();
      if (data.chats && data.chats.length > 0) {
        setChats(data.chats.map(chat => ({
          id: chat.id,
          title: chat.title,
          is_locked: Boolean(chat.is_locked),
          draft: "",
          messages: []
        })));
        if (!currentChatId) {
          setCurrentChatId(data.chats[0].id);
          loadChatMessages(data.chats[0].id);
        }
      } else {
        // Create initial chat if none exist
        createNewChat();
      }
    } catch (error) {
      console.error("Failed to load chats:", error);
      createNewChat();
    }
  };

  const loadChatState = async (chatId) => {
    try {
      const response = await fetch(CHAT_STATE_API_URL(chatId));
      const data = await response.json();
      if (data.success && data.state) {
        setChats(prev => prev.map(chat =>
          chat.id === chatId
            ? {
                ...chat,
                draft: data.state.current_draft ?? chat.draft,
                iteration_count: data.state.iteration_count ?? chat.iteration_count,
                draft_version: data.state.draft_version ?? chat.draft_version,
              }
            : chat
        ));
      }
    } catch (error) {
      console.error("Failed to load chat state:", error);
    }
  };

  const addEvent = useCallback((chatId, event) => {
    setChats(prev => prev.map(chat => {
      if (chat.id !== chatId) return chat;
      const existing = chat.events || [];
      const next = [...existing, { id: `${Date.now()}-${Math.random().toString(16).slice(2)}`, ts: Date.now(), ...event }];
      return { ...chat, events: next.slice(-250) };
    }));
  }, []);

  const loadChatMessages = async (chatId) => {
    try {
      const response = await fetch(`${CHATS_API_URL}/${chatId}`);
      const data = await response.json();
      setChats(prev => prev.map(chat =>
        chat.id === chatId
          ? {
              ...chat,
              is_locked: Boolean(data?.chat?.is_locked),
              messages: (data.messages || []).map(msg => ({
                ...msg,
                is_accepted: msg.is_accepted || false,
                iteration_count: msg.iteration_count || 0,
                draft_version: msg.draft_version || 1,
                thread_id: msg.thread_id || null,
              }))
            }
          : chat
      ));
      await loadChatState(chatId);
    } catch (error) {
      console.error("Failed to load chat messages:", error);
    }
  };

  const createNewChat = async () => {
    const newId = buildChatId();
    setChats(prev => {
      const nextIndex = prev.length + 1;
      const newChat = {
        id: newId,
        title: `Chat ${nextIndex}`,
        is_locked: false,
        draft: "",
        events: [],
        messages: [
          {
            id: `welcome-${newId}`,
            role: "assistant",
            content: "New chat started. Ask anything to begin.",
            message_type: "markdown",
          },
        ],
      };
      return [...prev, newChat];
    });
    setCurrentChatId(newId);
  };

  const currentChat = useMemo(
    () => chats.find((chat) => chat.id === currentChatId) ?? chats[0],
    [chats, currentChatId]
  );
  const draft = currentChat?.draft ?? "";

  const addMessage = useCallback((chatId, role, content, title, threadId = null) => {
    const id = `${Date.now()}-${role}`;
    setChats((prev) =>
      prev.map((chat) =>
        chat.id === chatId
          ? { ...chat, messages: [...chat.messages, { id, role, content, title, thread_id: threadId ?? streamRef.current.threadId }] }
          : chat
      )
    );
    return id;
  }, []);

  const updateStreamingMessage = useCallback((chatId, content, done, title, agentName, messageId, isComplete, threadIdOverride) => {
    setChats((prev) =>
      prev.map((chat) => {
        if (chat.id !== chatId) return chat;
        let nextMessages = [...chat.messages];
        const idx = nextMessages.findIndex((m) => m.id === streamRef.current.messageId);
        if (idx === -1) {
          nextMessages.push({
            id: streamRef.current.messageId,
            role: "assistant",
            content,
            title: done ? undefined : title,
            agent_name: agentName,
            done,
            is_accepted: false,
            iteration_count: 0,
            draft_version: 1,
            thread_id: threadIdOverride || streamRef.current.threadId,
          });
        } else {
          nextMessages[idx] = {
            ...nextMessages[idx],
            role: "assistant",
            content,
            done,
            title: done ? undefined : title ?? nextMessages[idx].title,
            agent_name: agentName ?? nextMessages[idx].agent_name,
            is_complete: isComplete,
            thread_id: nextMessages[idx].thread_id || threadIdOverride || streamRef.current.threadId,
          };
        }
        // After streaming completes, keep the final message with agent info
        return { ...chat, messages: nextMessages, draft: done ? content : chat.draft };
      })
    );
    if (done) {
      streamRef.current = { chatId: null, messageId: null, threadId: null };
      setActiveAgent(null);
    }
  }, []);

  const appendToStreamingMessage = useCallback((chatId, delta, agentName, threadIdOverride) => {
    if (!delta) return;
    setChats((prev) =>
      prev.map((chat) => {
        if (chat.id !== chatId) return chat;
        let nextMessages = [...chat.messages];
        const idx = nextMessages.findIndex((m) => m.id === streamRef.current.messageId);
        if (idx === -1) {
          nextMessages.push({
            id: streamRef.current.messageId,
            role: "assistant",
            content: delta,
            title: undefined,
            agent_name: agentName,
            done: false,
            is_accepted: false,
            iteration_count: 0,
            draft_version: 1,
            thread_id: threadIdOverride || streamRef.current.threadId,
          });
        } else {
          nextMessages[idx] = {
            ...nextMessages[idx],
            content: (nextMessages[idx].content || "") + delta,
            agent_name: agentName ?? nextMessages[idx].agent_name,
            done: false,
            thread_id: nextMessages[idx].thread_id || threadIdOverride || streamRef.current.threadId,
          };
        }
        return { ...chat, messages: nextMessages };
      })
    );
  }, []);

  const handleSend = useCallback(
    async (event, action = "process", customDraft = null, parentMessageId = null, threadIdOverride = null) => {
      if (event) event.preventDefault();
      if (isStreaming) return;

      const targetChatId = currentChatId || buildChatId();
      const isTargetLocked = Boolean(currentChatId && currentChatId === targetChatId && currentChat?.is_locked);
      if (isTargetLocked) {
        addEvent(targetChatId, { kind: "blocked", agent: "System", text: "Chat is finalized. Start a new chat." });
        return;
      }
      if (!currentChatId) {
        // ensure UI has a chat to attach messages to
        const bootstrapChat = {
          id: targetChatId,
          title: `Chat ${chats.length + 1}`,
          is_locked: false,
          draft: "",
          events: [],
          messages: [],
        };
        setChats(prev => [...prev, bootstrapChat]);
        setCurrentChatId(targetChatId);
      }

      const messageToSend = customDraft || prompt.trim() || editContent.trim();
      const currentDraft = customDraft || (isEditing ? editContent : "");
      // IMPORTANT (resume semantics):
      // The backend checkpoints LangGraph by `thread_id`. To "resume exactly where it left off",
      // `thread_id` must be stable across refresh/reconnect. We use `chat_id` as the default.
      const threadId = threadIdOverride || targetChatId;

      // Don't add user message if we're editing existing content
      if (action === "process" && !customDraft) {
        addMessage(targetChatId, "user", messageToSend, undefined, threadId);
      }

      setIsStreaming(true);
      setIsEditing(false);
      streamRef.current = { chatId: targetChatId, messageId: `${Date.now()}-assistant`, threadId };
      setActiveAgent("Supervisor");
      addEvent(targetChatId, { kind: "run.start", agent: "Supervisor", text: `Run started (${action})` });

      try {
        const response = await fetch(API_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: messageToSend,
            draft: currentDraft,
            chat_id: targetChatId,
            thread_id: threadId,
            user_id: userId,
            action: action,
            parent_message_id: parentMessageId,
          }),
        });

        if (!response.body) {
          throw new Error("Streaming not supported in this browser/environment.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        // Stream ndjson chunks
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            if (!line.trim()) continue;
            const payload = JSON.parse(line);

            // Status updates: update the header/pill only.
            if (payload.type === "status") {
              if (!payload.done) setActiveAgent(payload.agent_name || "Agent");
              addEvent(targetChatId, { kind: "status", agent: payload.agent_name || "Agent", text: payload.content || "" });
              continue;
            }

            if (payload.type === "trace") {
              addEvent(targetChatId, {
                kind: "trace",
                agent: payload.agent_name || "Agent",
                severity: payload.severity,
                issue_type: payload.issue_type,
                recommendation: payload.recommendation,
                excerpt: payload.excerpt,
                line_ref: payload.line_ref,
                timestamp: payload.timestamp,
              });
              continue;
            }

            if (payload.type === "plan") {
              addEvent(targetChatId, { kind: "plan", agent: payload.agent_name || "Supervisor", checklist: payload.checklist || [] });
              continue;
            }

            if (!payload.done) setActiveAgent(payload.agent_name || "Agent");
            else setActiveAgent(null);

            // Final review: show ONLY the final response, and surface Approve/Edit buttons on it.
            if (payload.type === "review") {
              const finalMarkdown = payload.final_markdown || "";
              const threadIdFromPayload = payload.thread_id || threadId;
              const messageId = payload.message_id || `final-${Date.now()}`;

              addEvent(targetChatId, { kind: "review", agent: "Human Review", text: "Final response ready for approval/edit." });

              setChats((prev) =>
                prev.map((chat) => {
                  if (chat.id !== targetChatId) return chat;
                  const existsIdx = (chat.messages || []).findIndex((m) => m.id === messageId);
                  const nextMsg = {
                    id: messageId,
                    role: "assistant",
                    content: finalMarkdown,
                    agent_name: payload.agent_name || "CBT Agent",
                    done: true,
                    is_accepted: false,
                    message_type: "final_pending",
                    thread_id: threadIdFromPayload,
                  };
                  const nextMessages = [...(chat.messages || [])];
                  if (existsIdx >= 0) nextMessages[existsIdx] = { ...nextMessages[existsIdx], ...nextMsg };
                  else nextMessages.push(nextMsg);
                  return { ...chat, messages: nextMessages, draft: finalMarkdown };
                })
              );

              setActiveAgent(null);
              break;
            }

            // Errors: show a Resume button if backend indicates can_resume.
            if (payload.type === "error" || payload.error) {
              const errText = payload.content || "Something went wrong.";
              const threadIdFromPayload = payload.thread_id || threadId;
              const canResume = Boolean(payload.can_resume);
              setChats((prev) =>
                prev.map((chat) => {
                  if (chat.id !== targetChatId) return chat;
                  const nextMessages = [...(chat.messages || [])];
                  nextMessages.push({
                    id: `err-${Date.now()}`,
                    role: "assistant",
                    content: errText,
                    agent_name: "Error",
                    done: true,
                    message_type: "error",
                    can_resume: canResume,
                    thread_id: threadIdFromPayload,
                  });
                  return { ...chat, messages: nextMessages };
                })
              );
              addEvent(targetChatId, { kind: "error", agent: "Error", text: errText });
              setActiveAgent(null);
              break;
            }

            const title = payload.agent_name || "Processing";
            const text = payload.done && payload.final_markdown ? payload.final_markdown : payload.content;
            updateStreamingMessage(targetChatId, text, payload.done, title, payload.agent_name, payload.message_id, payload.is_complete, payload.thread_id || threadId);
            if (payload.type === "final") {
              addEvent(targetChatId, { kind: "final", agent: payload.agent_name || "Agent", text: "Run completed." });
            }
          }
        }
      } catch (error) {
        updateStreamingMessage(targetChatId, `Something went wrong: ${error.message}`, true, "Error", "Error", null, false, threadId);
        addEvent(targetChatId, { kind: "error", agent: "Error", text: error.message || "Unknown error" });
      } finally {
        setIsStreaming(false);
        setPrompt("");
        setEditContent("");
        setEditParentId(null);
        setEditThreadId(null);
        setActiveAgent(null);
      }
    },
    [addEvent, addMessage, currentChat?.is_locked, currentChatId, prompt, editContent, isEditing, isStreaming, updateStreamingMessage, buildChatId, chats.length, userId]
  );

  const disabledReason = useMemo(() => {
    if (isStreaming) return "Streaming in progress...";
    if (currentChat?.is_locked) return "This chat is finalized. Start a new chat.";
    if (!prompt.trim() && !draft.trim()) return "Type a prompt or edit the draft to resend.";
    return null;
  }, [currentChat?.is_locked, draft, isStreaming, prompt]);

  const handleDraftChange = (value) => {
    setChats((prev) =>
      prev.map((chat) => (chat.id === currentChatId ? { ...chat, draft: value } : chat))
    );
  };

  const startNewChat = () => {
    if (isStreaming) return;
    const newId = buildChatId();
    const newChat = {
      id: newId,
      title: `Chat ${chats.length + 1}`,
      is_locked: false,
      draft: "",
      events: [],
      messages: [
        {
          id: `welcome-${newId}`,
          role: "assistant",
          content: "New chat started. Ask anything to begin.",
          message_type: "markdown",
        },
      ],
    };
    setChats((prev) => [...prev, newChat]);
    setCurrentChatId(newId);
    setPrompt("");
    setIsEditing(false);
    setEditContent("");
  };

  const switchChat = (chatId) => {
    if (isStreaming) return;
    setCurrentChatId(chatId);
    loadChatMessages(chatId);
    setPrompt("");
    setIsEditing(false);
    setEditContent("");
    setActiveAgent(null);
  };

  const handleAccept = useCallback(async (message) => {
    if (isStreaming) return;
    const messageId = message.id;
    const threadId = message.thread_id || streamRef.current.threadId || currentChatId;

    // Call backend to mark as accepted and resume graph
    try {
      const response = await fetch(CHAT_ACCEPT_API_URL(currentChatId), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: threadId, message_id: messageId }),
      });
      const result = await response.json();

      if (result.success) {
        setChats((prev) =>
          prev.map((chat) => (chat.id === currentChatId ? { ...chat, is_locked: true } : chat))
        );
        // After acceptance, reload chat messages to get final state
        await loadChatMessages(currentChatId);
        // Show confirmation and lock chat
        addMessage(currentChatId, "assistant", "Response is stored. Start a new chat to ask something else.", undefined, threadId);
      } else {
        console.error("Failed to accept:", result.error);
      }
    } catch (error) {
      console.error("Failed to accept:", error);
    }
  }, [currentChatId, isStreaming, loadChatMessages, addMessage]);

  const handleEdit = useCallback((message) => {
    if (isStreaming) return;
    setIsEditing(true);
    setEditContent(message.content);
    setEditParentId(message.id);
    setEditThreadId(message.thread_id || streamRef.current.threadId || currentChatId);
    // Focus will be handled by the textarea ref
  }, [isStreaming]);

  const handleEditSubmit = useCallback(async (parentMessageId) => {
    if (!editContent.trim() || isStreaming) return;
    const threadId = editThreadId || streamRef.current.threadId || currentChatId;

    try {
      // Store the edited final response (this also resumes the interrupt and locks the chat)
      const editResponse = await fetch(CHAT_EDIT_API_URL(currentChatId), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edited_content: editContent,
          message_id: parentMessageId,
          thread_id: threadId,
        }),
      });

      const editResult = await editResponse.json();

      if (editResult.success) {
        setIsEditing(false);
        setEditContent("");
        setEditParentId(null);
        setEditThreadId(null);
        setChats((prev) =>
          prev.map((chat) => (chat.id === currentChatId ? { ...chat, is_locked: true } : chat))
        );
        await loadChatMessages(currentChatId);
        addMessage(currentChatId, "assistant", "Edited response is stored. Start a new chat to ask something else.", undefined, threadId);
      } else {
        console.error("Failed to submit edit:", editResult.error);
      }
    } catch (error) {
      console.error("Failed to submit edit:", error);
    }
  }, [editContent, isStreaming, currentChatId, loadChatMessages, addMessage, editThreadId]);

  const handleEditCancel = useCallback(() => {
    setIsEditing(false);
    setEditContent("");
    setEditParentId(null);
    setEditThreadId(null);
  }, []);

  const toggleSidebar = () => setIsSidebarVisible((prev) => !prev);
  const toggleInspector = () => setIsInspectorVisible((prev) => !prev);

  const currentEvents = currentChat?.events || [];

  return (
    <div className="page">
      <header className="header">
        <div>
          <div className="title">CBT Agent Assistant</div>
          <div className="subtitle">AI-powered CBT exercise creation with iterative refinement.</div>
        </div>
        <div className="header-actions">
          <button className="btn secondary small" onClick={toggleSidebar}>
            {isSidebarVisible ? "Hide Chats" : "Show Chats"}
          </button>
          <button className="btn secondary small" onClick={toggleInspector}>
            {isInspectorVisible ? "Hide Inspector" : "Show Inspector"}
          </button>
          <span className={`pill ${isStreaming ? "pill-live" : "pill-idle"}`}>
            {isStreaming ? `Running: ${activeAgent || "Agent pipeline"}` : "Ready"}
          </span>
        </div>
      </header>

      <main className={`layout ${isSidebarVisible && isInspectorVisible ? "three-col" : isSidebarVisible ? "two-col" : isInspectorVisible ? "two-col-right" : ""}`}>
        {isSidebarVisible && (
          <aside className="sidebar">
            <div className="sidebar-header">
              <div className="sidebar-title">Chats</div>
              <button className="btn secondary" onClick={startNewChat} disabled={isStreaming}>
                + New Chat
              </button>
            </div>
            <div className="sidebar-list">
              {chats.map((chat) => {
                const last = chat.messages[chat.messages.length - 1];
                return (
                  <button
                    key={chat.id}
                    className={`chat-tab ${chat.id === currentChatId ? "active" : ""}`}
                    onClick={() => switchChat(chat.id)}
                    disabled={isStreaming}
                  >
                    <div className="chat-tab-title">{chat.title}</div>
                    <div className="chat-tab-preview">
                      {last ? last.content.slice(0, 60) : "No messages yet."}
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>
        )}

        <section className="content-area">
          <section className="chat">
            {currentChat?.messages.map((msg) => (
              <article key={msg.id} className={`bubble ${msg.role}`}>
                <div className="bubble-label">
                  {msg.role === "user" ? "You" : msg.agent_name || "CBT Agent"}
                  {msg.iteration_count > 0 && (
                    <span className="iteration-badge">v{msg.draft_version}</span>
                  )}
                </div>
                {msg.agent_name && !msg.done ? (
                  <div className="bubble-title">{msg.agent_name} is working...</div>
                ) : null}
                <div className="bubble-body">
                  {msg.role === "assistant" ? <ReactMarkdown>{msg.content}</ReactMarkdown> : msg.content}
                </div>
                {msg.role === "assistant" && msg.done && !msg.is_accepted && msg.message_type === "final_pending" && !currentChat?.is_locked && (
                  <div className="bubble-actions">
                    <button
                      className="btn small accept-btn"
                      onClick={() => handleAccept(msg)}
                      disabled={isStreaming}
                    >
                      ✓ Approve
                    </button>
                    <button
                      className="btn small edit-btn"
                      onClick={() => handleEdit(msg)}
                      disabled={isStreaming}
                    >
                      ✏️ Edit
                    </button>
                  </div>
                )}
                {msg.role === "assistant" && msg.done && msg.message_type === "error" && msg.can_resume && !currentChat?.is_locked && (
                  <div className="bubble-actions">
                    <button
                      className="btn small"
                      onClick={() => handleSend(null, "resume", "resume", null, msg.thread_id || currentChatId)}
                      disabled={isStreaming}
                    >
                      ↻ Resume from checkpoint
                    </button>
                  </div>
                )}
                {msg.is_accepted && (
                  <div className="bubble-accepted">
                    ✓ Accepted
                  </div>
                )}
              </article>
            ))}
          </section>

          <section className="composer">
            {isEditing ? (
              <div className="input-stack">
                <label className="field-label">
                  Edit the CBT exercise content
                </label>
                <textarea
                  className="text-input draft"
                  rows={12}
                  value={editContent}
                  onChange={(e) => setEditContent(e.target.value)}
                  placeholder="Edit the markdown content..."
                  disabled={isStreaming}
                  autoFocus
                />

                <div className="form-footer">
                  <button
                    className="btn"
                    onClick={() => handleEditSubmit(editParentId)}
                    disabled={isStreaming || !editContent.trim()}
                  >
                    {isStreaming ? "Processing..." : "Send Edited Version"}
                  </button>
                  <button
                    className="btn secondary"
                    onClick={handleEditCancel}
                    disabled={isStreaming}
                  >
                    Cancel
                  </button>
                  <div className="hint">
                    Make your edits and click "Send Edited Version" to continue the refinement process.
                  </div>
                </div>
              </div>
            ) : (
              currentChat?.is_locked ? (
                <div className="input-stack">
                  <div className="hint">
                    This chat is finalized and the response is stored. Start a new chat to ask something else.
                  </div>
                  <button className="btn" onClick={startNewChat} disabled={isStreaming}>
                    + Start New Chat
                  </button>
                </div>
              ) : (
                <form className="input-stack" onSubmit={handleSend}>
                <label className="field-label" htmlFor="prompt">
                  Describe the CBT exercise you want to create
                </label>
                <textarea
                  id="prompt"
                  className="text-input"
                  rows={4}
                  placeholder="E.g., 'Create a CBT exercise for managing anxiety during public speaking' or 'Help me design a thought record worksheet'..."
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  disabled={isStreaming || Boolean(currentChat?.is_locked)}
                />

                <div className="form-footer">
                  <button className="btn" type="submit" disabled={Boolean(disabledReason)}>
                    {isStreaming ? "Processing..." : "Create CBT Exercise"}
                  </button>
                  <div className="hint">
                    {disabledReason ?? "The CBT agents will analyze, refine, and create your exercise based on clinical best practices."}
                  </div>
                </div>
              </form>
              )
            )}
          </section>
        </section>

        {isInspectorVisible && (
          <aside className="inspector">
            <div className="inspector-header">
              <div className="inspector-title">Live Inspector</div>
              <div className="inspector-subtitle">Streaming agent actions (no hidden reasoning)</div>
            </div>
            <div className="inspector-metrics">
              <div className="metric">
                <div className="metric-k">Chat</div>
                <div className="metric-v">{currentChatId || "—"}</div>
              </div>
              <div className="metric">
                <div className="metric-k">Thread</div>
                <div className="metric-v">{streamRef.current.threadId || currentChatId || "—"}</div>
              </div>
              <div className="metric">
                <div className="metric-k">Status</div>
                <div className="metric-v">{isStreaming ? (activeAgent || "Running") : "Idle"}</div>
              </div>
            </div>
            <div className="timeline">
              {currentEvents.length === 0 ? (
                <div className="timeline-empty">Start a run to see real-time agent actions and trace events.</div>
              ) : (
                currentEvents.slice().reverse().map((e) => (
                  <div key={e.id} className={`timeline-item kind-${e.kind}`}>
                    <div className="timeline-top">
                      <div className="timeline-agent">{e.agent || "Agent"}</div>
                      <div className={`timeline-kind ${e.severity ? `sev-${String(e.severity).toLowerCase()}` : ""}`}>
                        {e.kind}{e.severity ? ` • ${e.severity}` : ""}
                      </div>
                    </div>
                    {e.kind === "trace" ? (
                      <div className="timeline-body">
                        <div className="trace-meta">{e.issue_type || "note"}{e.line_ref ? ` • ${e.line_ref}` : ""}</div>
                        <div className="trace-rec">{e.recommendation || ""}</div>
                        {e.excerpt ? <div className="trace-excerpt">“{e.excerpt}”</div> : null}
                      </div>
                    ) : e.kind === "plan" ? (
                      <div className="timeline-body">
                        <div className="trace-meta">revision checklist</div>
                        <div className="plan-list">
                          {(e.checklist || []).slice(0, 6).map((it, idx) => (
                            <div key={idx} className="plan-item">
                              <span className="plan-prio">{it.priority || "P1"}</span>
                              <span className="plan-text">{it.action || ""}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <div className="timeline-body">{e.text || ""}</div>
                    )}
                  </div>
                ))
              )}
            </div>
          </aside>
        )}
      </main>
    </div>
  );
}

export default App;

