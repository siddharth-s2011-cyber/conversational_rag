import { useRef, useState } from "react";

export default function Sidebar({
  user,
  sessions,
  activeSessionId,
  documents,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onUploadDocument,
  onLogout,
}) {
  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");

  async function handleFileChange(e) {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setUploadStatus("");
    try {
      const result = await onUploadDocument(file);
      setUploadStatus(`Added ${result.chunks_added} chunks from ${result.filename}`);
    } catch (err) {
      setUploadStatus(`Error: ${err.message}`);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  return (
    <aside className="sidebar" aria-label="Chat navigation and knowledge base">
      <div className="sidebar-header">
        <h2 className="brand-title">RAG Chatbot</h2>
        <button type="button" className="primary-btn" onClick={onNewChat}>
          + New Chat
        </button>
      </div>

      <div className="sidebar-section sessions-section">
        <h3>Chats</h3>
        <div className="scroll-list">
          {sessions.length === 0 ? (
            <p className="muted-text">No chats yet.</p>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                className={`session-row ${session.id === activeSessionId ? "active" : ""}`}
              >
                <button
                  type="button"
                  className="session-select"
                  onClick={() => onSelectSession(session.id)}
                >
                  {session.title}
                </button>
                <button
                  type="button"
                  className="session-delete"
                  aria-label={`Delete chat ${session.title}`}
                  onClick={() => onDeleteSession(session.id)}
                >
                  ×
                </button>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="sidebar-section docs-section">
        <div className="docs-header">
          <h3>Knowledge Base</h3>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md"
            className="visually-hidden"
            onChange={handleFileChange}
          />
          <button
            type="button"
            className="ghost-btn"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? "Uploading..." : "+ Upload"}
          </button>
        </div>

        {uploadStatus && (
          <p className="status-note" role="status">
            {uploadStatus}
          </p>
        )}

        <ul className="doc-list">
          {documents.length === 0 ? (
            <li className="muted-text">No documents uploaded yet.</li>
          ) : (
            documents.map((docName) => <li key={docName}>{docName}</li>)
          )}
        </ul>
      </div>

      <div className="sidebar-footer">
        <span className="user-badge">{user.username}</span>
        <button type="button" className="ghost-btn" onClick={onLogout}>
          Log out
        </button>
      </div>
    </aside>
  );
}
