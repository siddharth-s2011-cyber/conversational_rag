import json
import math
import re
import time
from functools import lru_cache

from google import genai
from google.genai import types
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.config import get_settings


@lru_cache
def get_gemini_client() -> genai.Client:
    settings = get_settings()
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY must be set when using Gemini providers.")
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(code in msg for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


class GeminiEmbeddings(Embeddings):
    """LangChain Embeddings adapter using the official google-genai SDK."""

    def __init__(self, batch_size: int = 100) -> None:
        self.settings = get_settings()
        self.batch_size = batch_size

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        client = get_gemini_client()
        for attempt in range(4):
            try:
                response = client.models.embed_content(
                    model=self.settings.GEMINI_EMBEDDING_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.settings.GEMINI_EMBEDDING_DIM,
                    ),
                )
                return [_l2_normalize(list(item.values)) for item in response.embeddings]
            except Exception as exc:
                if _is_transient_gemini_error(exc) and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError("Embedding request failed after retries.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]


class GeminiChatAdapter:
    """Minimal ChatModel-compatible wrapper around google-genai generate_content."""

    def __init__(self, temperature: float = 0.2) -> None:
        self.settings = get_settings()
        self.temperature = temperature

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        client = get_gemini_client()
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            text = str(msg.content)
            if isinstance(msg, SystemMessage):
                system_parts.append(text)
            elif isinstance(msg, AIMessage):
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=text)],
                    )
                )
            elif isinstance(msg, HumanMessage):
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=text)],
                    )
                )

        if not contents:
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="")],
                )
            ]

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction="\n\n".join(system_parts) if system_parts else None,
        )

        candidate_models = list(
            dict.fromkeys(
                [
                    self.settings.GEMINI_MODEL,
                    "gemini-3.5-flash-lite",
                    "gemini-flash-latest",
                ]
            )
        )

        last_exc: Exception | None = None
        for model_name in candidate_models:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    return AIMessage(content=(response.text or "").strip())
                except Exception as exc:
                    last_exc = exc
                    if _is_transient_gemini_error(exc) and attempt == 0:
                        time.sleep(1.5)
                        continue
                    if _is_transient_gemini_error(exc) or "NOT_FOUND" in str(exc).upper():
                        break
                    raise

        assert last_exc is not None
        raise last_exc


def gemini_rerank_candidates(
    query: str,
    candidates: list[Document],
    top_k: int,
) -> list[tuple[Document, float]]:
    """Lightweight listwise reranker using Gemini so Render avoids PyTorch RAM overhead."""
    if not candidates:
        return []

    numbered = "\n\n".join(
        f"[{i}] {doc.page_content[:600]}"
        for i, doc in enumerate(candidates)
    )
    prompt = [
        SystemMessage(
            content=(
                "You are a search relevance judge. Rank the candidate passages by how directly "
                "they answer the query. Return ONLY a JSON array of candidate indices from most "
                "relevant to least relevant, e.g. [2, 0, 5, 1]."
            )
        ),
        HumanMessage(content=f"Query: {query}\n\nCandidates:\n{numbered}"),
    ]

    try:
        raw = GeminiChatAdapter(temperature=0.0).invoke(prompt).content
        match = re.search(r"\[[\d,\s]+\]", raw)
        order = json.loads(match.group(0)) if match else []
    except Exception:
        order = []

    seen: set[int] = set()
    ranked_indices: list[int] = []
    for idx in order:
        if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
            seen.add(idx)
            ranked_indices.append(idx)

    for idx in range(len(candidates)):
        if idx not in seen:
            ranked_indices.append(idx)

    selected = ranked_indices[:top_k]
    total = max(len(selected), 1)
    return [
        (candidates[idx], round(1.0 - (pos / (total + 1)), 4))
        for pos, idx in enumerate(selected)
    ]
