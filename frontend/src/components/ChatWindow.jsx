import { useEffect, useRef, useState } from "react";

export default function ChatWindow({
  messages,
  sending,
  error,
  onSendMessage,
}) {
  const [input, setInput] = useState("");
  const bottomAnchorRef = useRef(null);

  useEffect(() => {
    bottomAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  function handleSubmit(e) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput("");
    onSendMessage(trimmed);
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  return (
    <main className="chat-main">
      <div className="messages-scroll" aria-live="polite">
        <div className="messages-thread">
          {messages.length === 0 && !sending ? (
            <div className="empty-chat">
              <h2>Ask anything about your documents</h2>
              <p className="muted-text">
                Upload a PDF, Markdown, or TXT file in the sidebar, then start chatting.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <article key={msg.id} className={`message-bubble ${msg.role}`}>
                <div className="message-meta">
                  <strong>{msg.role === "user" ? "You" : "Assistant"}</strong>
                  {msg.cacheHit && <span className="cache-badge">Redis Cache Hit</span>}
                </div>

                <div className="message-content">{msg.content}</div>

                {msg.sources && msg.sources.length > 0 && (
                  <details className="sources-box">
                    <summary>Sources ({msg.sources.length} chunks)</summary>
                    <ul>
                      {msg.sources.map((src, idx) => (
                        <li key={`${src.source}-${src.chunk_index}-${idx}`}>
                          <strong>
                            [{idx + 1}] {src.source}
                            {src.page != null ? ` · Page ${src.page}` : ""}
                          </strong>{" "}
                          <span className="muted-text">(score: {src.score})</span>
                          <p>{src.content}</p>
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </article>
            ))
          )}

          {sending && (
            <div className="message-bubble assistant thinking" role="status">
              <div className="message-meta">
                <strong>Assistant</strong>
              </div>
              <div className="thinking-dots">
                Running hybrid retrieval &amp; ChatOllama...
              </div>
            </div>
          )}

          <div ref={bottomAnchorRef} />
        </div>
      </div>

      <div className="composer-wrap">
        {error && (
          <div className="error-banner" role="alert">
            {error}
          </div>
        )}

        <form className="composer" onSubmit={handleSubmit}>
          <label htmlFor="chat-input" className="visually-hidden">
            Message
          </label>
          <textarea
            id="chat-input"
            name="message"
            rows={2}
            placeholder="Message RAG Assistant... (Enter to send, Shift+Enter for new line)"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={sending}
          />
          <button type="submit" className="primary-btn" disabled={sending || !input.trim()}>
            Send
          </button>
        </form>
      </div>
    </main>
  );
}
