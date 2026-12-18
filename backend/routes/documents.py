"""Document management, page preview, re-indexing, search, summary, comparison, and extraction."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.dependencies import ServiceContainer, get_container
from backend.models import (
    ActivityItem,
    CitationItem,
    CompareRequest,
    CompareResponse,
    DeleteDocumentResponse,
    DocumentDetailResponse,
    DocumentItem,
    DocumentListResponse,
    DocumentPagePreviewResponse,
    ExtractionResponse,
    SearchRequest,
    SearchResponse,
    SummaryResponse,
    UploadFileResult,
    WorkspaceStats,
)
from services.gemini_service import (
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiServiceError,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _to_document_item(record) -> DocumentItem:
    return DocumentItem(
        document_id=record.document_id,
        filename=record.filename,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        character_count=record.character_count,
        upload_date=record.upload_date,
        status=record.status,
        message=record.message,
        warnings=record.warnings,
    )


def _handle_intelligence_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, GeminiConfigurationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, GeminiRateLimitError):
        return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc))
    if isinstance(exc, GeminiServiceError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unexpected error: {exc}",
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(container: ServiceContainer = Depends(get_container)) -> DocumentListResponse:
    """List all uploaded documents, workspace metrics, and recent real activity."""
    records = container.document_service.list_documents()
    stats = container.document_service.get_statistics()
    events = container.activity_service.list_recent(limit=15)
    return DocumentListResponse(
        documents=[_to_document_item(r) for r in records],
        stats=WorkspaceStats(**stats),
        recent_activity=[
            ActivityItem(
                timestamp=e.timestamp,
                action=e.action,
                target=e.target,
                detail=e.detail,
                status=e.status,
            )
            for e in events
        ],
    )


@router.post("/search", response_model=SearchResponse)
def search_documents(
    payload: SearchRequest,
    container: ServiceContainer = Depends(get_container),
) -> SearchResponse:
    """Search across indexed document chunks using hybrid keyword + semantic search."""
    hits = container.rag_pipeline.search_documents(
        query=payload.query,
        document_ids=payload.document_ids,
        limit=payload.limit,
    )
    items = [
        CitationItem(
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            excerpt=c.excerpt,
            score=c.score,
        )
        for c in hits
    ]
    return SearchResponse(query=payload.query, results=items, total_hits=len(items))


@router.post("/compare", response_model=CompareResponse)
def compare_documents(
    payload: CompareRequest,
    container: ServiceContainer = Depends(get_container),
) -> CompareResponse:
    """Compare two uploaded documents side by side using Gemini."""
    try:
        result = container.rag_pipeline.compare_documents(
            doc_a_id=payload.doc_a_id,
            doc_b_id=payload.doc_b_id,
            focus=payload.focus,
        )
        return CompareResponse(
            doc_a_id=result.doc_a_id,
            doc_a_filename=result.doc_a_filename,
            doc_b_id=result.doc_b_id,
            doc_b_filename=result.doc_b_filename,
            comparison=result.comparison,
            model_used=result.model_used,
        )
    except Exception as exc:
        raise _handle_intelligence_error(exc) from exc


@router.get("/{document_id}", response_model=DocumentItem)
def get_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> DocumentItem:
    """Fetch metadata for a specific document."""
    record = container.document_service.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return _to_document_item(record)


@router.get("/{document_id}/details", response_model=DocumentDetailResponse)
def get_document_details(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> DocumentDetailResponse:
    """Fetch extended document metadata, disk availability, and section previews."""
    try:
        details = container.document_service.get_document_details(document_id)
        return DocumentDetailResponse(
            document=_to_document_item(details["document"]),
            pdf_available=details["pdf_available"],
            chunk_preview=details["chunk_preview"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{document_id}/page/{page_number}", response_model=DocumentPagePreviewResponse)
def get_document_page_preview(
    document_id: str,
    page_number: int,
    container: ServiceContainer = Depends(get_container),
) -> DocumentPagePreviewResponse:
    """Render a specific page image and text for citation navigation."""
    if container.document_service.get_document(document_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    try:
        page_data = container.document_service.render_document_page(
            document_id=document_id,
            page_number=page_number,
        )
        return DocumentPagePreviewResponse(**page_data)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/{document_id}/reindex", response_model=UploadFileResult)
def reindex_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> UploadFileResult:
    """Re-chunk and re-embed an existing stored document with current retrieval settings."""
    if container.document_service.get_document(document_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    outcome = container.document_service.reindex_document(document_id)
    if outcome.status == "error":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=outcome.message)
    return UploadFileResult(
        filename=outcome.filename,
        status=outcome.status,
        message=outcome.message,
        warnings=outcome.warnings,
        document=_to_document_item(outcome.document) if outcome.document else None,
    )


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> DeleteDocumentResponse:
    """Safely remove a document, its stored PDF file, and all its ChromaDB vectors."""
    record = container.document_service.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    deleted = container.document_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' could not be deleted.",
        )
    return DeleteDocumentResponse(
        deleted=True,
        document_id=document_id,
        message=f"Deleted '{record.filename}' and all associated vector embeddings.",
    )


@router.post("/{document_id}/summarize", response_model=SummaryResponse)
def summarize_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> SummaryResponse:
    """Generate a source-cited summary of the specified document."""
    if container.document_service.get_document(document_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    try:
        result = container.rag_pipeline.summarize_document(document_id=document_id)
        return SummaryResponse(
            document_id=result.document_id,
            filename=result.filename,
            summary=result.summary,
            pages_covered=result.pages_covered,
            truncated=result.truncated,
            model_used=result.model_used,
        )
    except Exception as exc:
        raise _handle_intelligence_error(exc) from exc


@router.post("/{document_id}/extract", response_model=ExtractionResponse)
def extract_key_info(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> ExtractionResponse:
    """Extract key dates, names/entities, amounts, clauses, and obligations/deadlines."""
    if container.document_service.get_document(document_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    try:
        result = container.rag_pipeline.extract_key_info(document_id=document_id)
        return ExtractionResponse(
            document_id=result.document_id,
            filename=result.filename,
            dates=result.dates,
            names_and_entities=result.names_and_entities,
            amounts_and_numbers=result.amounts_and_numbers,
            important_clauses=result.important_clauses,
            obligations_and_deadlines=result.obligations_and_deadlines,
            model_used=result.model_used,
        )
    except Exception as exc:
        raise _handle_intelligence_error(exc) from exc
