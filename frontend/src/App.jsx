import { useEffect, useRef, useState } from "react";
import {
  createSession,
  deleteSession,
  fetchMessages,
  listDocuments,
  listSessions,
  sendMessage,
  uploadDocument,
} from "./api/client";
import ChatWindow from "./components/ChatWindow";
import Sidebar from "./components/Sidebar";
import { useAuth } from "./context/AuthContext";
import AuthPage from "./pages/AuthPage";

export default function App() {
  const { user, authLoading, logout } = useAuth();

  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState("");
  const skipNextLoadRef = useRef(false);

  useEffect(() => {
    if (!user) {
      setSessions([]);
      setActiveSessionId(null);
      setMessages([]);
      setDocuments([]);
      return;
    }

    async function loadInitialData() {
      try {
        const [loadedSessions, docsData] = await Promise.all([
          listSessions(),
          listDocuments(),
        ]);
        setSessions(loadedSessions);
        setDocuments(docsData.documents || []);
        if (loadedSessions.length > 0) {
          setActiveSessionId(loadedSessions[0].id);
        }
      } catch (err) {
        setChatError(err.message);
      }
    }

    loadInitialData();
  }, [user]);

  useEffect(() => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }
    if (skipNextLoadRef.current) {
      skipNextLoadRef.current = false;
      return;
    }

    async function loadMessages() {
      setChatError("");
      try {
        const data = await fetchMessages(activeSessionId);
        setMessages(data);
      } catch (err) {
        setChatError(err.message);
      }
    }

    loadMessages();
  }, [activeSessionId]);

  async function handleNewChat() {
    setChatError("");
    const session = await createSession();
    setSessions((prev) => [session, ...prev]);
    setActiveSessionId(session.id);
    setMessages([]);
  }

  async function handleDeleteSession(sessionId) {
    await deleteSession(sessionId);
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== sessionId);
      if (activeSessionId === sessionId) {
        setActiveSessionId(remaining.length > 0 ? remaining[0].id : null);
      }
      return remaining;
    });
  }

  async function handleUploadDocument(file) {
    const result = await uploadDocument(file);
    const docsData = await listDocuments();
    setDocuments(docsData.documents || []);
    return result;
  }

  async function handleSendMessage(content) {
    setChatError("");
    setSending(true);

    const tempId = `temp-${Date.now()}`;
    const optimisticUserMsg = {
      id: tempId,
      role: "user",
      content,
      sources: null,
    };
    setMessages((prev) => [...prev, optimisticUserMsg]);

    try {
      let targetSessionId = activeSessionId;
      if (!targetSessionId) {
        const created = await createSession();
        setSessions((prev) => [created, ...prev]);
        skipNextLoadRef.current = true;
        setActiveSessionId(created.id);
        targetSessionId = created.id;
      }

      const response = await sendMessage(targetSessionId, content);
      const assistantWithBadge = {
        ...response.assistant_message,
        cacheHit: response.cache_hit,
      };
      setMessages((prev) => [
        ...prev.map((m) => (m.id === tempId ? response.user_message : m)),
        assistantWithBadge,
      ]);

      const updatedSessions = await listSessions();
      setSessions(updatedSessions);
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== tempId));
      setChatError(err.message);
    } finally {
      setSending(false);
    }
  }

  if (authLoading) {
    return <div className="loading-screen">Checking session...</div>;
  }

  if (!user) {
    return <AuthPage />;
  }

  return (
    <div className="app-shell">
      <Sidebar
        user={user}
        sessions={sessions}
        activeSessionId={activeSessionId}
        documents={documents}
        onSelectSession={setActiveSessionId}
        onNewChat={handleNewChat}
        onDeleteSession={handleDeleteSession}
        onUploadDocument={handleUploadDocument}
        onLogout={logout}
      />
      <ChatWindow
        messages={messages}
        sending={sending}
        error={chatError}
        onSendMessage={handleSendMessage}
      />
    </div>
  );
}
