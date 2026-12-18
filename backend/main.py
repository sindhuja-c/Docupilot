"""FastAPI application entrypoint for DocuPilot backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import configure_logging, get_settings
from backend.dependencies import get_container
from backend.routes import chat, documents, health, upload

settings = get_settings()
logger = configure_logging(settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize directories, vector store, and document registry on startup."""
    active_settings = get_settings()
    active_settings.ensure_directories()
    get_container()
    logger.info(
        "DocuPilot backend started (model=%s, gemini_configured=%s)",
        active_settings.gemini_model,
        active_settings.is_gemini_configured(),
    )
    yield
    logger.info("DocuPilot backend shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI Business Document Intelligence Assistant REST API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled backend exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal error occurred. Check logs/docupilot.log for details."},
    )


@app.get("/", tags=["Root"])
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


app.include_router(health.router)
app.include_router(upload.router)
app.include_router(documents.router)
app.include_router(chat.router)
