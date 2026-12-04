from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings
from app.rag.retriever import get_llm, hybrid_retrieve_and_rerank


class RagState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    rewritten_query: str
    retrieved_docs: list[dict]
    answer: str


def contextualize_query_node(state: RagState) -> dict:
    messages = state["messages"]
    latest_question = str(messages[-1].content)

    if len(messages) <= 1:
        return {"rewritten_query": latest_question}

    recent_history = messages[-7:-1]
    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in recent_history
    )

    llm = get_llm(temperature=0.0)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Given the chat history and the latest user question, rewrite the latest question "
                    "into a standalone search query that makes sense without the chat history. "
                    "Do NOT answer the question. Return ONLY the rewritten query."
                )
            ),
            HumanMessage(
                content=f"Chat History:\n{history_text}\n\nLatest Question: {latest_question}"
            ),
        ]
    )
    rewritten = response.content.strip() or latest_question
    return {"rewritten_query": rewritten}


def _extract_page_number(metadata: dict) -> int | None:
    if isinstance(metadata.get("page_number"), int):
        return metadata["page_number"]
    if isinstance(metadata.get("page"), int):
        return metadata["page"] + 1
    label = metadata.get("page_label")
    if isinstance(label, str) and label.isdigit():
        return int(label)
    return None


def retrieve_node(state: RagState) -> dict:
    ranked_chunks = hybrid_retrieve_and_rerank(state["rewritten_query"], top_k=4)
    serialized_docs = [
        {
            "content": item.document.page_content,
            "source": item.document.metadata.get("source", "unknown"),
            "page": _extract_page_number(item.document.metadata),
            "chunk_index": item.document.metadata.get("chunk_index", -1),
            "score": round(item.rerank_score, 4),
        }
        for item in ranked_chunks
    ]
    return {"retrieved_docs": serialized_docs}


def generate_node(state: RagState) -> dict:
    docs = state.get("retrieved_docs", [])

    if docs:
        blocks = []
        for i, d in enumerate(docs, start=1):
            page_part = f", page {d['page']}" if d.get("page") is not None else ""
            blocks.append(
                f"[{i}] (source: {d['source']}{page_part}, score: {d['score']})\n{d['content']}"
            )
        context_block = "\n\n".join(blocks)
    else:
        context_block = "No relevant documents were found in the knowledge base."

    system_prompt = SystemMessage(
        content=(
            "You are a helpful AI assistant. Answer the user's question using the retrieved context below. "
            "Cite sources using [1], [2], etc. and mention the exact page number when available. "
            "If the answer is not in the context, clearly say so instead of fabricating facts.\n\n"
            f"Retrieved Context:\n{context_block}"
        )
    )

    llm = get_llm(temperature=0.2)
    recent_messages = state["messages"][-8:]
    response = llm.invoke([system_prompt, *recent_messages])

    return {
        "messages": [AIMessage(content=response.content)],
        "answer": response.content,
    }


@lru_cache
def get_pg_pool() -> ConnectionPool:
    settings = get_settings()
    return ConnectionPool(
        conninfo=settings.psycopg_database_url,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )


@lru_cache
def get_rag_graph():
    checkpointer = PostgresSaver(get_pg_pool())
    checkpointer.setup()

    builder = StateGraph(RagState)
    builder.add_node("contextualize_query", contextualize_query_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "contextualize_query")
    builder.add_edge("contextualize_query", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile(checkpointer=checkpointer)


def run_rag_turn(thread_id: str, user_message: str) -> dict:
    graph = get_rag_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )
    return {
        "answer": result["answer"],
        "rewritten_query": result["rewritten_query"],
        "sources": result.get("retrieved_docs", []),
    }
