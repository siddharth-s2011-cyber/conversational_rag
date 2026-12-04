import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.rag.ingestion import (
    fetch_all_chunks_from_qdrant,
    get_embeddings,
    get_vector_store,
)


@dataclass
class RankedChunk:
    document: Document
    rerank_score: float


@lru_cache
def get_llm(temperature: float = 0.2):
    settings = get_settings()
    if settings.LLM_PROVIDER.lower() == "gemini":
        from app.rag.providers import GeminiChatAdapter

        return GeminiChatAdapter(temperature=temperature)

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=temperature,
    )


@lru_cache
def get_reranker():
    settings = get_settings()
    if settings.RERANK_PROVIDER.lower() != "cross_encoder":
        return None

    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.RERANKER_MODEL, device="cpu")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25IndexManager:
    """Keeps an in-memory BM25 index synced with chunks stored in Qdrant."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._bm25: BM25Okapi | None = None

    def refresh(self) -> None:
        docs = fetch_all_chunks_from_qdrant()
        self._docs = docs
        if docs:
            tokenized_corpus = [tokenize(doc.page_content) for doc in docs]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def add_documents(self, new_docs: list[Document]) -> None:
        if not new_docs:
            return
        self._docs.extend(new_docs)
        tokenized_corpus = [tokenize(doc.page_content) for doc in self._docs]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, k: int = 8) -> list[Document]:
        if self._bm25 is None:
            self.refresh()
        if self._bm25 is None or not self._docs:
            return []

        scores = self._bm25.get_scores(tokenize(query))
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )
        return [
            self._docs[i]
            for i in ranked_indices[:k]
            if scores[i] > 0
        ]

    def list_sources(self) -> list[str]:
        return sorted(
            {
                str(doc.metadata.get("source"))
                for doc in self._docs
                if doc.metadata.get("source")
            }
        )


bm25_manager = BM25IndexManager()


def generate_multi_queries(query: str, num_variants: int = 3) -> list[str]:
    llm = get_llm(temperature=0.3)
    prompt = [
        SystemMessage(
            content=(
                "You generate search query variations to improve document retrieval. "
                f"Generate {num_variants} diverse alternative search queries for the user's question. "
                "Output ONLY one query per line, with no numbering, bullets, or extra text."
            )
        ),
        HumanMessage(content=query),
    ]
    response = llm.invoke(prompt)
    raw_lines = response.content.splitlines()

    variants: list[str] = []
    for line in raw_lines:
        cleaned = re.sub(r"^[\d\.\-\*\)\s]+", "", line).strip().strip('"')
        if cleaned and cleaned.lower() != query.lower():
            variants.append(cleaned)

    return [query, *variants[:num_variants]]


def generate_hyde_document(query: str) -> str:
    llm = get_llm(temperature=0.3)
    prompt = [
        SystemMessage(
            content=(
                "Write a concise, factual 1-paragraph passage that directly answers the question "
                "as if it came from technical documentation. Do not mention that you are guessing."
            )
        ),
        HumanMessage(content=query),
    ]
    response = llm.invoke(prompt)
    return response.content.strip() or query


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    max_candidates: int = 12,
) -> list[Document]:
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            doc_key = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            doc_map[doc_key] = doc
            scores[doc_key] = scores.get(doc_key, 0.0) + (1.0 / (rrf_k + rank))

    sorted_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    return [doc_map[key] for key in sorted_keys[:max_candidates]]


def cross_encoder_rerank(
    query: str,
    candidates: list[Document],
    top_k: int = 4,
) -> list[RankedChunk]:
    if not candidates:
        return []

    settings = get_settings()
    mode = settings.RERANK_PROVIDER.lower()

    if mode == "gemini":
        from app.rag.providers import gemini_rerank_candidates

        ranked_pairs = gemini_rerank_candidates(query, candidates, top_k=top_k)
        return [
            RankedChunk(document=doc, rerank_score=score)
            for doc, score in ranked_pairs
        ]

    if mode == "none":
        total = max(min(len(candidates), top_k), 1)
        return [
            RankedChunk(document=doc, rerank_score=round(1.0 - (i / (total + 1)), 4))
            for i, doc in enumerate(candidates[:top_k])
        ]

    reranker = get_reranker()
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = reranker.predict(pairs)

    ranked = [
        RankedChunk(document=doc, rerank_score=float(score))
        for doc, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: item.rerank_score, reverse=True)
    return ranked[:top_k]


def hybrid_retrieve_and_rerank(query: str, top_k: int = 4) -> list[RankedChunk]:
    vector_store = get_vector_store()
    embeddings = get_embeddings()

    queries = generate_multi_queries(query, num_variants=3)
    hyde_text = generate_hyde_document(query)
    hyde_vector = embeddings.embed_query(hyde_text)

    ranked_lists: list[list[Document]] = []

    for q in queries:
        mmr_docs = vector_store.max_marginal_relevance_search(
            query=q,
            k=6,
            fetch_k=15,
            lambda_mult=0.6,
        )
        ranked_lists.append(mmr_docs)

    hyde_docs = vector_store.similarity_search_by_vector(
        embedding=hyde_vector,
        k=6,
    )
    ranked_lists.append(hyde_docs)

    for q in queries:
        bm25_docs = bm25_manager.search(q, k=6)
        ranked_lists.append(bm25_docs)

    fused_candidates = reciprocal_rank_fusion(
        ranked_lists=ranked_lists,
        rrf_k=60,
        max_candidates=12,
    )

    return cross_encoder_rerank(
        query=query,
        candidates=fused_candidates,
        top_k=top_k,
    )
