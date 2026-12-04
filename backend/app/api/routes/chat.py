from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.cache import ChatCache
from app.core.security import get_current_user
from app.db.database import get_db
from app.db.models import ChatSession, Message, User
from app.rag.graph import get_rag_graph, run_rag_turn
from app.schemas.chat import (
    ChatSessionCreate,
    ChatSessionResponse,
    MessageResponse,
    SendMessageRequest,
    SendMessageResponse,
)

router = APIRouter(prefix="/api/chats", tags=["Chats"])


def _get_owned_session(db: Session, session_id: str, user_id: int) -> ChatSession:
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found",
        )
    return session


@router.post("", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED)
def create_session(
    payload: ChatSessionCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ChatSessionResponse:
    session = ChatSession(user_id=current_user.id, title=payload.title.strip())
    db.add(session)
    db.commit()
    db.refresh(session)
    return ChatSessionResponse.model_validate(session)


@router.get("", response_model=list[ChatSessionResponse])
def list_sessions(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[ChatSessionResponse]:
    sessions = db.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == current_user.id)
        .order_by(ChatSession.updated_at.desc())
    ).all()
    return [ChatSessionResponse.model_validate(s) for s in sessions]


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> None:
    session = _get_owned_session(db, session_id, current_user.id)
    db.delete(session)
    db.commit()
    ChatCache().invalidate_session_messages(session_id)


@router.get("/{session_id}/messages", response_model=list[MessageResponse])
def get_session_messages(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[MessageResponse]:
    _get_owned_session(db, session_id, current_user.id)
    cache = ChatCache()

    cached = cache.get_session_messages(session_id)
    if cached is not None:
        return [MessageResponse(**item) for item in cached]

    messages = db.scalars(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
    ).all()

    responses = [MessageResponse.model_validate(m) for m in messages]
    cache.set_session_messages(
        session_id,
        [r.model_dump(mode="json") for r in responses],
    )
    return responses


@router.post("/{session_id}/messages", response_model=SendMessageResponse)
def send_message(
    session_id: str,
    payload: SendMessageRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> SendMessageResponse:
    session = _get_owned_session(db, session_id, current_user.id)
    cache = ChatCache()

    existing_count = db.scalar(
        select(func.count(Message.id)).where(Message.session_id == session_id)
    ) or 0

    if existing_count == 0 and session.title == "New Chat":
        session.title = payload.content.strip()[:45]

    user_msg = Message(
        session_id=session_id,
        role="user",
        content=payload.content.strip(),
    )
    db.add(user_msg)
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    user_text = user_msg.content
    user_msg_resp = MessageResponse.model_validate(user_msg)
    cache.invalidate_session_messages(session_id)

    cache_hit = False
    cached_rag = cache.get_rag_answer(user_text) if existing_count == 0 else None

    if cached_rag is not None:
        answer = cached_rag["answer"]
        sources = cached_rag["sources"]
        cache_hit = True
        get_rag_graph().update_state(
            {"configurable": {"thread_id": session_id}},
            {
                "messages": [
                    HumanMessage(content=user_text),
                    AIMessage(content=answer),
                ]
            },
        )
    else:
        rag_result = run_rag_turn(thread_id=session_id, user_message=user_text)
        answer = rag_result["answer"]
        sources = rag_result["sources"]
        cache.set_rag_answer(
            rag_result["rewritten_query"],
            {"answer": answer, "sources": sources},
        )

    assistant_msg = Message(
        session_id=session_id,
        role="assistant",
        content=answer,
        sources=sources,
    )
    db.add(assistant_msg)
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    assistant_msg_resp = MessageResponse.model_validate(assistant_msg)

    cache.invalidate_session_messages(session_id)

    return SendMessageResponse(
        user_message=user_msg_resp,
        assistant_message=assistant_msg_resp,
        cache_hit=cache_hit,
    )
