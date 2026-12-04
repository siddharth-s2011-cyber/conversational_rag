import shutil
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.cache import ChatCache
from app.core.security import get_current_user
from app.db.models import User
from app.rag.ingestion import ingest_file_chunks
from app.rag.retriever import bm25_manager
from app.schemas.chat import IngestResponse

router = APIRouter(prefix="/api/documents", tags=["Documents"])

DOCS_DIR = Path("data/docs")
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


@router.get("")
def list_documents(
    _current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, list[str]]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    disk_files = {
        f.name
        for f in DOCS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
    }
    indexed_files = set(bm25_manager.list_sources())
    return {"documents": sorted(disk_files | indexed_files)}


@router.post("/upload", response_model=IngestResponse)
def upload_document(
    _current_user: Annotated[User, Depends(get_current_user)],
    file: UploadFile = File(...),
) -> IngestResponse:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing filename",
        )

    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Allowed: .pdf, .txt, .md",
        )

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = DOCS_DIR / safe_name

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks = ingest_file_chunks(dest_path)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No readable text could be extracted from this file.",
        )

    bm25_manager.add_documents(chunks)
    corpus_version = ChatCache().bump_corpus_version()

    return IngestResponse(
        filename=safe_name,
        chunks_added=len(chunks),
        corpus_version=corpus_version,
    )
