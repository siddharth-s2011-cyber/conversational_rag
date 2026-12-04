import hashlib
import json
import logging
from functools import lru_cache

import redis

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_redis_client() -> redis.Redis | None:
    settings = get_settings()
    url = settings.REDIS_URL.strip().strip('"').strip("'")
    if not url.startswith(("redis://", "rediss://", "unix://")):
        logger.warning(
            "Invalid or missing REDIS_URL scheme; Redis caching disabled until a redis:// or rediss:// URL is set."
        )
        return None
    try:
        return redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
    except Exception as exc:
        logger.warning("Failed to initialize Redis client; caching disabled: %s", exc)
        return None


class ChatCache:
    """Handles Redis caching for session message histories and RAG responses."""

    CORPUS_VERSION_KEY = "rag:corpus_version"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = get_redis_client()

    def _messages_key(self, session_id: str) -> str:
        return f"chat:messages:{session_id}"

    def get_session_messages(self, session_id: str) -> list[dict] | None:
        if self.client is None:
            return None
        try:
            raw = self.client.get(self._messages_key(session_id))
            return json.loads(raw) if raw is not None else None
        except redis.RedisError as exc:
            logger.warning("Redis get_session_messages failed: %s", exc)
            return None

    def set_session_messages(self, session_id: str, messages: list[dict]) -> None:
        if self.client is None:
            return
        try:
            self.client.setex(
                name=self._messages_key(session_id),
                time=self.settings.CACHE_TTL_SECONDS,
                value=json.dumps(messages),
            )
        except redis.RedisError as exc:
            logger.warning("Redis set_session_messages failed: %s", exc)

    def invalidate_session_messages(self, session_id: str) -> None:
        if self.client is None:
            return
        try:
            self.client.delete(self._messages_key(session_id))
        except redis.RedisError as exc:
            logger.warning("Redis invalidate_session_messages failed: %s", exc)

    def get_corpus_version(self) -> int:
        if self.client is None:
            return 1
        try:
            version = self.client.get(self.CORPUS_VERSION_KEY)
            return int(version) if version is not None else 1
        except redis.RedisError as exc:
            logger.warning("Redis get_corpus_version failed: %s", exc)
            return 1

    def bump_corpus_version(self) -> int:
        if self.client is None:
            return 1
        try:
            return int(self.client.incr(self.CORPUS_VERSION_KEY))
        except redis.RedisError as exc:
            logger.warning("Redis bump_corpus_version failed: %s", exc)
            return 1

    def _rag_answer_key(self, query: str) -> str:
        version = self.get_corpus_version()
        normalized = " ".join(query.lower().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"rag:answer:v{version}:{digest}"

    def get_rag_answer(self, query: str) -> dict | None:
        if self.client is None:
            return None
        try:
            raw = self.client.get(self._rag_answer_key(query))
            return json.loads(raw) if raw is not None else None
        except redis.RedisError as exc:
            logger.warning("Redis get_rag_answer failed: %s", exc)
            return None

    def set_rag_answer(self, query: str, payload: dict) -> None:
        if self.client is None:
            return
        try:
            self.client.setex(
                name=self._rag_answer_key(query),
                time=self.settings.CACHE_TTL_SECONDS,
                value=json.dumps(payload),
            )
        except redis.RedisError as exc:
            logger.warning("Redis set_rag_answer failed: %s", exc)
