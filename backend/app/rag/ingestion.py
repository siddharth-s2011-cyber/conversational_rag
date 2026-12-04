from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> Embeddings:
    settings = get_settings()
    if settings.EMBEDDING_PROVIDER.lower() == "gemini":
        from app.rag.providers import GeminiEmbeddings

        return GeminiEmbeddings()

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY or None,
        timeout=20,
    )


def ensure_collection_exists() -> None:
    settings = get_settings()
    client = get_qdrant_client()

    if not client.collection_exists(settings.QDRANT_COLLECTION):
        vector_size = len(get_embeddings().embed_query("dimension check"))
        client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )


def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()
    ensure_collection_exists()
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.QDRANT_COLLECTION,
        embedding=get_embeddings(),
    )


def load_single_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = file_path.name
        if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
            doc.metadata["page_number"] = doc.metadata["page"] + 1
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def ingest_file_chunks(file_path: Path) -> list[Document]:
    raw_docs = load_single_file(file_path)
    chunks = split_documents(raw_docs)
    if not chunks:
        return []
    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    return chunks


def ingest_file(file_path: Path) -> int:
    return len(ingest_file_chunks(file_path))


def ingest_directory(docs_dir: Path) -> int:
    total_chunks = 0
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}:
            total_chunks += ingest_file(path)
    return total_chunks


def fetch_all_chunks_from_qdrant() -> list[Document]:
    settings = get_settings()
    client = get_qdrant_client()
    ensure_collection_exists()

    documents: list[Document] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            text = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            if text:
                documents.append(Document(page_content=text, metadata=metadata))

        if offset is None:
            break

    return documents
