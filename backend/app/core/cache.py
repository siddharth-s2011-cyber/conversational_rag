import hashlib
import json
import logging
from functools import lru_cache

import redis

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_redis_client() -> redis.Redis:
    settings = get_settings()
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


class ChatCache:
    """Handles Redis caching for session message histories and RAG responses."""

    CORPUS_VERSION_KEY = "rag:corpus_version"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = get_redis_client()

    def _messages_key(self, session_id: str) -> str:
        return f"chat:messages:{session_id}"

    def get_session_messages(self, session_id: str) -> list[dict] | None:
        try:
            raw = self.client.get(self._messages_key(session_id))
            return json.loads(raw) if raw is not None else None
        except redis.RedisError as exc:
            logger.warning("Redis get_session_messages failed: %s", exc)
            return None

    def set_session_messages(self, session_id: str, messages: list[dict]) -> None:
        try:
            self.client.setex(
                name=self._messages_key(session_id),
                time=self.settings.CACHE_TTL_SECONDS,
                value=json.dumps(messages),
            )
        except redis.RedisError as exc:
            logger.warning("Redis set_session_messages failed: %s", exc)

    def invalidate_session_messages(self, session_id: str) -> None:
        try:
            self.client.delete(self._messages_key(session_id))
        except redis.RedisError as exc:
            logger.warning("Redis invalidate_session_messages failed: %s", exc)

    def get_corpus_version(self) -> int:
        try:
            version = self.client.get(self.CORPUS_VERSION_KEY)
            return int(version) if version is not None else 1
        except redis.RedisError as exc:
            logger.warning("Redis get_corpus_version failed: %s", exc)
            return 1

    def bump_corpus_version(self) -> int:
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
        try:
            raw = self.client.get(self._rag_answer_key(query))
            return json.loads(raw) if raw is not None else None
        except redis.RedisError as exc:
            logger.warning("Redis get_rag_answer failed: %s", exc)
            return None

    def set_rag_answer(self, query: str, payload: dict) -> None:
        try:
            self.client.setex(
                name=self._rag_answer_key(query),
                time=self.settings.CACHE_TTL_SECONDS,
                value=json.dumps(payload),
            )
        except redis.RedisError as exc:
            logger.warning("Redis set_rag_answer failed: %s", exc)
