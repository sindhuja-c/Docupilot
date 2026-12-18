"""Multi-PDF document upload and indexing routes."""

from __future__ import annotations

from typing import List
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.dependencies import ServiceContainer, get_container
from backend.models import DocumentItem, UploadFileResult, UploadResponse

router = APIRouter(prefix="/api/upload", tags=["Upload"])


def _record_to_item(record) -> DocumentItem:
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


@router.post("", response_model=UploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    container: ServiceContainer = Depends(get_container),
) -> UploadResponse:
    """Upload and index one or more PDF files with validation and deduplication."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least one PDF file to upload.",
        )

    results: List[UploadFileResult] = []
    indexed_count = 0
    duplicate_count = 0
    failed_count = 0
    max_bytes = container.settings.max_upload_size_bytes

    for upload in files:
        filename = upload.filename or "document.pdf"
        try:
            # Read at most max_bytes + 1 so oversized uploads do not exhaust memory.
            chunks = []
            bytes_read = 0
            oversized = False
            while True:
                piece = await upload.read(1024 * 1024)
                if not piece:
                    break
                bytes_read += len(piece)
                if bytes_read > max_bytes:
                    oversized = True
                    break
                chunks.append(piece)

            if oversized:
                max_mb = container.settings.max_upload_size_mb
                results.append(
                    UploadFileResult(
                        filename=filename,
                        status="error",
                        message=f"File '{filename}' exceeds the {max_mb} MB upload size limit.",
                    )
                )
                failed_count += 1
                continue

            content = b"".join(chunks)
            outcome = container.document_service.ingest_pdf(filename=filename, content=content)

            if outcome.status == "indexed":
                indexed_count += 1
            elif outcome.status == "duplicate":
                duplicate_count += 1
            else:
                failed_count += 1

            results.append(
                UploadFileResult(
                    filename=outcome.filename,
                    status=outcome.status,
                    message=outcome.message,
                    warnings=outcome.warnings,
                    document=_record_to_item(outcome.document) if outcome.document else None,
                )
            )
        finally:
            await upload.close()

    return UploadResponse(
        results=results,
        indexed_count=indexed_count,
        duplicate_count=duplicate_count,
        failed_count=failed_count,
    )
