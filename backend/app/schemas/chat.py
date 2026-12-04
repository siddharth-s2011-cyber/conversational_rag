from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SourceChunk(BaseModel):
    content: str
    source: str
    page: int | None = None
    chunk_index: int
    score: float


class ChatSessionCreate(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=200)


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    role: str
    content: str
    sources: list[SourceChunk] | None = None
    created_at: datetime


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class SendMessageResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse
    cache_hit: bool = False


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int
    corpus_version: int
