"""Health check and non-secret configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.config import get_env_setup_instructions, reload_settings
from backend.dependencies import ServiceContainer, get_container
from backend.models import (
    AvailableModelsResponse,
    HealthResponse,
    SettingsResponse,
    SettingsUpdateRequest,
)
from services.gemini_service import GeminiConfigurationError, GeminiService, GeminiServiceError

router = APIRouter(prefix="/api/health", tags=["Health & Settings"])


def _settings_to_response(settings) -> SettingsResponse:
    return SettingsResponse(
        gemini_configured=settings.is_gemini_configured(),
        masked_api_key=settings.masked_api_key(),
        gemini_model=settings.gemini_model,
        fallback_models=settings.fallback_models_list,
        gemini_temperature=settings.gemini_temperature,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k_results=settings.top_k_results,
        similarity_threshold=settings.similarity_threshold,
        max_upload_size_mb=settings.max_upload_size_mb,
        env_setup_instructions=get_env_setup_instructions(),
    )


@router.get("", response_model=HealthResponse)
def health_check(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    """Return backend health, API key readiness, vector DB health, and document metrics."""
    settings = container.settings
    stats = container.document_service.get_statistics()
    try:
        vector_count = container.vector_store.count()
        vector_status = "connected"
    except Exception:
        vector_count = 0
        vector_status = "error"

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        gemini_configured=settings.is_gemini_configured(),
        masked_api_key=settings.masked_api_key(),
        gemini_model=settings.gemini_model,
        embedding_model=settings.embedding_model,
        vector_db_status=vector_status,
        vector_count=vector_count,
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
        total_pages=stats["total_pages"],
        total_storage_mb=stats["total_storage_mb"],
    )


@router.get("/settings", response_model=SettingsResponse)
def get_runtime_settings(container: ServiceContainer = Depends(get_container)) -> SettingsResponse:
    """Return non-sensitive runtime configuration and .env setup guidance."""
    return _settings_to_response(container.settings)


@router.put("/settings", response_model=SettingsResponse)
def update_runtime_settings(
    payload: SettingsUpdateRequest,
    container: ServiceContainer = Depends(get_container),
) -> SettingsResponse:
    """Update and apply real runtime parameters across backend services."""
    settings = container.settings

    new_chunk_size = payload.chunk_size if payload.chunk_size is not None else settings.chunk_size
    new_chunk_overlap = payload.chunk_overlap if payload.chunk_overlap is not None else settings.chunk_overlap
    if new_chunk_overlap >= new_chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chunk overlap must be strictly smaller than chunk size.",
        )

    if payload.gemini_model is not None:
        settings.gemini_model = payload.gemini_model.strip()
    if payload.gemini_temperature is not None:
        settings.gemini_temperature = payload.gemini_temperature
    if payload.top_k_results is not None:
        settings.top_k_results = payload.top_k_results
    if payload.similarity_threshold is not None:
        settings.similarity_threshold = payload.similarity_threshold
    if payload.chunk_size is not None:
        settings.chunk_size = payload.chunk_size
    if payload.chunk_overlap is not None:
        settings.chunk_overlap = payload.chunk_overlap
    if payload.max_upload_size_mb is not None:
        settings.max_upload_size_mb = payload.max_upload_size_mb

    container.apply_runtime_settings()
    return _settings_to_response(settings)


@router.post("/reload-config", response_model=SettingsResponse)
def reload_env_configuration(container: ServiceContainer = Depends(get_container)) -> SettingsResponse:
    """Reload `.env` file so newly added GEMINI_API_KEY takes effect immediately."""
    new_settings = reload_settings()
    container.settings = new_settings
    container.apply_runtime_settings()
    return _settings_to_response(new_settings)


@router.get("/models", response_model=AvailableModelsResponse)
def list_gemini_models(container: ServiceContainer = Depends(get_container)) -> AvailableModelsResponse:
    """Verify Gemini API key connectivity and return available Gemini text models."""
    settings = container.settings
    if not isinstance(container.gemini_service, GeminiService):
        return AvailableModelsResponse(
            models=[settings.gemini_model],
            active_model=settings.gemini_model,
        )
    try:
        models = container.gemini_service.list_available_models()
        return AvailableModelsResponse(models=models, active_model=settings.gemini_model)
    except GeminiConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/vector-db")
def inspect_vector_database(
    limit: int = 50,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    """Return ChromaDB collection statistics, indexed documents, and stored chunk previews."""
    return container.vector_store.inspect_collection(limit=min(max(limit, 1), 200))
