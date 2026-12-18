"""Document lifecycle management: ingestion, deduplication, re-indexing, page rendering, and safe deletion."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional
import uuid

import pymupdf

from services.activity_service import ActivityService
from services.embedding_service import EmbedderProtocol, EmbeddingServiceError
from services.pdf_processor import PdfProcessingError, PdfProcessor, sanitize_filename
from services.text_splitter import PageAwareTextSplitter
from services.vector_store import ChromaVectorStore, VectorStoreError

logger = logging.getLogger("docupilot.document_service")


@dataclass
class DocumentRecord:
    """Persisted metadata record for an uploaded document."""

    document_id: str
    filename: str
    stored_filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    character_count: int
    upload_date: str
    status: str  # "indexed", "ocr_required", "error"
    message: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentRecord":
        return cls(
            document_id=str(data["document_id"]),
            filename=str(data["filename"]),
            stored_filename=str(data.get("stored_filename", "")),
            file_hash=str(data.get("file_hash", "")),
            file_size_bytes=int(data.get("file_size_bytes", 0)),
            page_count=int(data.get("page_count", 0)),
            chunk_count=int(data.get("chunk_count", 0)),
            character_count=int(data.get("character_count", 0)),
            upload_date=str(data.get("upload_date", "")),
            status=str(data.get("status", "indexed")),
            message=str(data.get("message", "")),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class UploadOutcome:
    """Outcome for a single PDF upload or re-index attempt."""

    filename: str
    status: str  # "indexed", "duplicate", "ocr_required", "error"
    message: str
    document: Optional[DocumentRecord] = None
    warnings: List[str] = field(default_factory=list)


class DocumentService:
    """Coordinates PDF extraction, chunking, embedding, indexing, page preview, and safe deletion."""

    def __init__(
        self,
        uploads_dir: Path | str,
        metadata_file: Path | str,
        pdf_processor: PdfProcessor,
        text_splitter: PageAwareTextSplitter,
        embedding_service: EmbedderProtocol,
        vector_store: ChromaVectorStore,
        activity_service: Optional[ActivityService] = None,
    ) -> None:
        self.uploads_dir = Path(uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = Path(metadata_file)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)

        self.pdf_processor = pdf_processor
        self.text_splitter = text_splitter
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.activity_service = activity_service
        self._lock = threading.RLock()

        if not self.metadata_file.exists():
            self._write_registry({})

    def _log_activity(self, action: str, target: str, detail: str, status: str = "success") -> None:
        if self.activity_service is not None:
            try:
                self.activity_service.record(action=action, target=target, detail=detail, status=status)
            except Exception as exc:
                logger.warning("Failed to record activity '%s': %s", action, exc)

    def _read_registry(self) -> Dict[str, DocumentRecord]:
        with self._lock:
            if not self.metadata_file.exists():
                return {}
            try:
                raw_text = self.metadata_file.read_text(encoding="utf-8")
                if not raw_text.strip():
                    return {}
                raw_data = json.loads(raw_text)
                return {
                    doc_id: DocumentRecord.from_dict(item)
                    for doc_id, item in raw_data.items()
                }
            except Exception as exc:
                logger.exception("Failed reading document registry at %s", self.metadata_file)
                raise RuntimeError(f"Could not read document registry: {exc}") from exc

    def _write_registry(self, records: Dict[str, DocumentRecord]) -> None:
        with self._lock:
            serialized = {doc_id: record.to_dict() for doc_id, record in records.items()}
            temp_path = self.metadata_file.with_suffix(".tmp")
            temp_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
            os.replace(temp_path, self.metadata_file)

    @staticmethod
    def _compute_sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def _safe_upload_path(self, stored_filename: str) -> Optional[Path]:
        if not stored_filename:
            return None
        base_dir = self.uploads_dir.resolve()
        candidate = (base_dir / Path(stored_filename).name).resolve()
        if candidate.parent != base_dir:
            return None
        return candidate

    def list_documents(self) -> List[DocumentRecord]:
        """Return all registered documents sorted newest first."""
        records = list(self._read_registry().values())
        records.sort(key=lambda r: r.upload_date, reverse=True)
        return records

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        """Fetch a single document record by ID."""
        return self._read_registry().get(document_id)

    def find_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        """Return an already-indexed document matching the given SHA-256 hash."""
        for record in self._read_registry().values():
            if record.file_hash == file_hash and record.status == "indexed":
                return record
        return None

    def ingest_pdf(self, filename: str, content: bytes) -> UploadOutcome:
        """Validate, deduplicate, extract, embed, and store a single PDF."""
        display_name = sanitize_filename(filename)
        file_hash = self._compute_sha256(content) if content else ""

        with self._lock:
            if file_hash:
                existing = self.find_by_hash(file_hash)
                if existing is not None:
                    logger.info(
                        "Duplicate PDF upload skipped: '%s' matches existing '%s' (%s)",
                        display_name,
                        existing.filename,
                        existing.document_id,
                    )
                    self._log_activity(
                        action="Duplicate Skipped",
                        target=display_name,
                        detail=f"Matches already-indexed '{existing.filename}'",
                        status="info",
                    )
                    return UploadOutcome(
                        filename=display_name,
                        status="duplicate",
                        message=(
                            f"'{display_name}' has already been indexed as '{existing.filename}' "
                            f"(uploaded {existing.upload_date[:10]}). Duplicate indexing was skipped."
                        ),
                        document=existing,
                    )

        try:
            extraction = self.pdf_processor.extract_text(filename, content)
        except PdfProcessingError as exc:
            logger.warning("PDF rejected (%s) for '%s': %s", exc.status_code, filename, exc)
            self._log_activity(
                action="Upload Rejected",
                target=display_name if filename else "unknown",
                detail=str(exc)[:140],
                status="warning",
            )
            return UploadOutcome(
                filename=display_name if filename else "unknown",
                status=exc.status_code,
                message=str(exc),
            )

        document_id = str(uuid.uuid4())
        upload_date = datetime.now(timezone.utc).isoformat()
        stored_filename = f"{document_id}_{extraction.filename}"
        saved_path = self._safe_upload_path(stored_filename)

        chunks = self.text_splitter.split_extraction(
            extraction=extraction,
            document_id=document_id,
            upload_date=upload_date,
        )
        if not chunks:
            return UploadOutcome(
                filename=extraction.filename,
                status="error",
                message=f"'{extraction.filename}' produced 0 indexable text chunks.",
            )

        try:
            embeddings = self.embedding_service.embed_documents([c.text for c in chunks])
            self.vector_store.upsert_chunks(chunks=chunks, embeddings=embeddings)

            if saved_path is not None:
                saved_path.write_bytes(content)

            record = DocumentRecord(
                document_id=document_id,
                filename=extraction.filename,
                stored_filename=stored_filename,
                file_hash=file_hash,
                file_size_bytes=len(content),
                page_count=extraction.total_pages,
                chunk_count=len(chunks),
                character_count=extraction.total_characters,
                upload_date=upload_date,
                status="indexed",
                message=(
                    f"Indexed {len(chunks)} section(s) across {extraction.total_pages} page(s)."
                ),
                warnings=extraction.warnings,
            )

            with self._lock:
                registry = self._read_registry()
                registry[document_id] = record
                self._write_registry(registry)

            self._log_activity(
                action="Document Indexed",
                target=record.filename,
                detail=f"{record.page_count} page(s), {record.chunk_count} section(s)",
                status="success",
            )
            logger.info(
                "Successfully indexed '%s' (id=%s, pages=%d, chunks=%d)",
                record.filename,
                document_id,
                record.page_count,
                record.chunk_count,
            )
            return UploadOutcome(
                filename=record.filename,
                status="indexed",
                message=record.message,
                document=record,
                warnings=record.warnings,
            )

        except (EmbeddingServiceError, VectorStoreError, OSError) as exc:
            logger.exception("Ingestion failed for '%s'; rolling back.", extraction.filename)
            try:
                self.vector_store.delete_document(document_id)
            except Exception:
                logger.warning("Cleanup of vectors failed during rollback for '%s'", document_id)
            if saved_path is not None and saved_path.exists():
                try:
                    saved_path.unlink()
                except OSError:
                    logger.warning("Cleanup of saved file failed during rollback for '%s'", saved_path)

            self._log_activity(
                action="Indexing Failed",
                target=extraction.filename,
                detail=str(exc)[:140],
                status="error",
            )
            return UploadOutcome(
                filename=extraction.filename,
                status="error",
                message=f"Processing failed for '{extraction.filename}': {exc}",
            )

    def reindex_document(self, document_id: str) -> UploadOutcome:
        """Re-extract, re-chunk, and re-embed an already stored PDF using active settings."""
        record = self.get_document(document_id)
        if record is None:
            raise ValueError(f"Document '{document_id}' not found.")

        file_path = self._safe_upload_path(record.stored_filename)
        if file_path is None or not file_path.exists():
            return UploadOutcome(
                filename=record.filename,
                status="error",
                message=(
                    f"Cannot re-index '{record.filename}' because the original PDF file is missing on disk."
                ),
                document=record,
            )

        content = file_path.read_bytes()
        try:
            extraction = self.pdf_processor.extract_text(record.filename, content)
        except PdfProcessingError as exc:
            return UploadOutcome(filename=record.filename, status=exc.status_code, message=str(exc))

        chunks = self.text_splitter.split_extraction(
            extraction=extraction,
            document_id=record.document_id,
            upload_date=record.upload_date,
        )
        if not chunks:
            return UploadOutcome(
                filename=record.filename,
                status="error",
                message=f"'{record.filename}' produced 0 indexable text chunks during re-indexing.",
            )

        try:
            embeddings = self.embedding_service.embed_documents([c.text for c in chunks])
            self.vector_store.delete_document(record.document_id)
            self.vector_store.upsert_chunks(chunks=chunks, embeddings=embeddings)

            updated_record = DocumentRecord(
                document_id=record.document_id,
                filename=record.filename,
                stored_filename=record.stored_filename,
                file_hash=record.file_hash,
                file_size_bytes=len(content),
                page_count=extraction.total_pages,
                chunk_count=len(chunks),
                character_count=extraction.total_characters,
                upload_date=record.upload_date,
                status="indexed",
                message=(
                    f"Re-indexed {len(chunks)} section(s) across {extraction.total_pages} page(s)."
                ),
                warnings=extraction.warnings,
            )

            with self._lock:
                registry = self._read_registry()
                registry[record.document_id] = updated_record
                self._write_registry(registry)

            self._log_activity(
                action="Document Re-indexed",
                target=updated_record.filename,
                detail=f"{updated_record.chunk_count} section(s) updated",
                status="success",
            )
            return UploadOutcome(
                filename=updated_record.filename,
                status="indexed",
                message=updated_record.message,
                document=updated_record,
                warnings=updated_record.warnings,
            )
        except (EmbeddingServiceError, VectorStoreError) as exc:
            logger.exception("Re-index failed for '%s'", record.filename)
            return UploadOutcome(
                filename=record.filename,
                status="error",
                message=f"Re-indexing failed for '{record.filename}': {exc}",
                document=record,
            )

    def render_document_page(self, document_id: str, page_number: int) -> dict:
        """Render a specific PDF page as PNG + text (with text fallback if file missing)."""
        record = self.get_document(document_id)
        if record is None:
            raise ValueError(f"Document '{document_id}' not found.")

        total_pages = max(1, record.page_count)
        if page_number < 1 or page_number > total_pages:
            raise ValueError(f"Page number must be between 1 and {total_pages}.")

        file_path = self._safe_upload_path(record.stored_filename)
        if file_path is not None and file_path.exists():
            doc = pymupdf.open(file_path)
            try:
                actual_total = len(doc)
                if page_number > actual_total:
                    raise ValueError(f"Page number must be between 1 and {actual_total}.")
                page = doc.load_page(page_number - 1)
                page_text = (page.get_text("text") or "").strip()
                pix = page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
                img_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                return {
                    "document_id": document_id,
                    "filename": record.filename,
                    "page_number": page_number,
                    "total_pages": actual_total,
                    "text": page_text,
                    "image_base64": img_b64,
                    "pdf_available": True,
                }
            finally:
                doc.close()

        # Fallback to indexed text chunks when original PDF is unavailable.
        chunks = [
            c for c in self.vector_store.get_document_chunks(document_id)
            if c.page_number == page_number
        ]
        fallback_text = "\n\n".join(c.text for c in chunks).strip()
        return {
            "document_id": document_id,
            "filename": record.filename,
            "page_number": page_number,
            "total_pages": total_pages,
            "text": fallback_text or "No indexed text found for this page.",
            "image_base64": None,
            "pdf_available": False,
        }

    def get_document_details(self, document_id: str) -> dict:
        """Return document metadata, PDF file availability, and sample indexed chunks."""
        record = self.get_document(document_id)
        if record is None:
            raise ValueError(f"Document '{document_id}' not found.")

        file_path = self._safe_upload_path(record.stored_filename)
        pdf_available = bool(file_path is not None and file_path.exists())
        chunks = self.vector_store.get_document_chunks(document_id)
        preview = [
            {
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "excerpt": " ".join(c.text.split())[:260],
            }
            for c in chunks[:15]
        ]
        return {
            "document": record,
            "pdf_available": pdf_available,
            "chunk_preview": preview,
        }

    def delete_document(self, document_id: str) -> bool:
        """Safely delete a document's vectors, stored PDF file, and registry entry."""
        with self._lock:
            registry = self._read_registry()
            record = registry.get(document_id)
            if record is None:
                return False

            self.vector_store.delete_document(document_id)

            file_path = self._safe_upload_path(record.stored_filename)
            if file_path is not None and file_path.exists():
                try:
                    file_path.unlink()
                except OSError as exc:
                    logger.warning("Could not delete PDF file '%s': %s", file_path, exc)

            del registry[document_id]
            self._write_registry(registry)
            self._log_activity(
                action="Document Deleted",
                target=record.filename,
                detail="Removed document file and vector embeddings",
                status="warning",
            )
            logger.info("Deleted document '%s' (%s)", record.filename, document_id)
            return True

    def get_statistics(self) -> dict:
        """Compute aggregate workspace statistics for the dashboard."""
        records = self.list_documents()
        indexed = [r for r in records if r.status == "indexed"]
        total_pages = sum(r.page_count for r in indexed)
        total_chunks = sum(r.chunk_count for r in indexed)
        total_bytes = sum(r.file_size_bytes for r in indexed)
        return {
            "total_documents": len(indexed),
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "vector_count": self.vector_store.count(),
            "total_storage_bytes": total_bytes,
            "total_storage_mb": round(total_bytes / (1024 * 1024), 2),
        }
