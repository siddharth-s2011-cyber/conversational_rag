import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import auth, chat, documents
from app.core.config import get_settings
from app.db.database import init_db
from app.rag.graph import get_rag_graph
from app.rag.ingestion import get_embeddings
from app.rag.retriever import bm25_manager, get_reranker

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    Path("data/docs").mkdir(parents=True, exist_ok=True)
    get_embeddings()
    if settings.RERANK_PROVIDER.lower() == "cross_encoder":
        get_reranker()
    get_rag_graph()
    try:
        bm25_manager.refresh()
    except Exception as exc:
        logger.warning("Could not warm BM25 index on startup (is Qdrant running?): %s", exc)
    yield


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)


@app.middleware("http")
async def catch_unhandled_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Server error: {exc}"},
        )


# Added AFTER catch_unhandled_errors so CORSMiddleware wraps 500 responses too
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(documents.router)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}
