const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export function getStoredToken() {
  return localStorage.getItem("access_token");
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem("access_token", token);
  } else {
    localStorage.removeItem("access_token");
  }
}

async function apiRequest(path, options = {}) {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});

  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const controller = new AbortController();
  const timeoutMs = options.body instanceof FormData ? 120000 : 60000;
  const timerId = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
      signal: controller.signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Request timed out. Please try again.");
    }
    throw err;
  } finally {
    clearTimeout(timerId);
  }

  if (response.status === 204) {
    return null;
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

export function registerUser(username, email, password) {
  return apiRequest("/api/auth/register", {
    method: "POST",
    body: JSON.stringify({ username, email, password }),
  });
}

export function loginUser(usernameOrEmail, password) {
  return apiRequest("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ username_or_email: usernameOrEmail, password }),
  });
}

export function fetchCurrentUser() {
  return apiRequest("/api/auth/me");
}

export function listSessions() {
  return apiRequest("/api/chats");
}

export function createSession(title = "New Chat") {
  return apiRequest("/api/chats", {
    method: "POST",
    body: JSON.stringify({ title }),
  });
}

export function deleteSession(sessionId) {
  return apiRequest(`/api/chats/${sessionId}`, {
    method: "DELETE",
  });
}

export function fetchMessages(sessionId) {
  return apiRequest(`/api/chats/${sessionId}/messages`);
}

export function sendMessage(sessionId, content) {
  return apiRequest(`/api/chats/${sessionId}/messages`, {
    method: "POST",
    body: JSON.stringify({ content }),
  });
}

export function listDocuments() {
  return apiRequest("/api/documents");
}

export function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest("/api/documents/upload", {
    method: "POST",
    body: formData,
  });
}
