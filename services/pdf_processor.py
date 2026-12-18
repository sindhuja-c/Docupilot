"""PDF validation and page-by-page text extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import List

import pymupdf

logger = logging.getLogger("docupilot.pdf_processor")

_MIN_SEARCHABLE_CHARS_PER_PAGE = 20
_MIN_TOTAL_SEARCHABLE_CHARS = 15


class PdfProcessingError(Exception):
    """Base exception for PDF validation and extraction errors."""

    status_code: str = "error"


class PdfValidationError(PdfProcessingError):
    """Raised when file type, size, header, encryption, or structure is invalid."""

    status_code = "error"


class EmptyPdfError(PdfProcessingError):
    """Raised when a PDF has pages with neither text nor embedded images."""

    status_code = "empty"


class ScannedPdfError(PdfProcessingError):
    """Raised when a PDF appears to be scanned/image-only and requires OCR."""

    status_code = "ocr_required"


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text and inspection metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    image_count: int


@dataclass
class PdfExtractionResult:
    """Result of validating and extracting text from a PDF document."""

    filename: str
    total_pages: int
    extracted_pages: List[ExtractedPage]
    total_characters: int
    scanned_page_numbers: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    raw_name = Path(filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", raw_name).strip()
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _normalize_page_text(raw_text: str) -> str:
    """Normalize line endings and excessive blank lines while preserving paragraphs."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


class PdfProcessor:
    """Validates uploaded PDFs and extracts page-indexed text with OCR detection."""

    def __init__(self, max_upload_size_bytes: int = 25 * 1024 * 1024) -> None:
        self.max_upload_size_bytes = max_upload_size_bytes

    def validate_upload(self, filename: str, content: bytes) -> str:
        """Validate filename extension, payload size, and PDF magic header."""
        if not filename or not filename.lower().endswith(".pdf"):
            raise PdfValidationError(
                f"Unsupported file type for '{filename or 'unknown'}'. Only PDF (.pdf) files are allowed."
            )

        if not content:
            raise PdfValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")

        if len(content) > self.max_upload_size_bytes:
            max_mb = round(self.max_upload_size_bytes / (1024 * 1024), 2)
            actual_mb = round(len(content) / (1024 * 1024), 2)
            raise PdfValidationError(
                f"File '{filename}' ({actual_mb} MB) exceeds the maximum allowed size of {max_mb} MB."
            )

        header_window = content[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
        if b"%PDF-" not in header_window:
            raise PdfValidationError(
                f"File '{filename}' does not appear to be a valid PDF document (missing %PDF header)."
            )

        return sanitize_filename(filename)

    def extract_text(self, filename: str, content: bytes) -> PdfExtractionResult:
        """Validate a PDF byte stream and extract text page by page."""
        safe_name = self.validate_upload(filename, content)

        try:
            doc = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            logger.warning("Failed to open PDF '%s': %s", safe_name, exc)
            raise PdfValidationError(
                f"Could not read '{safe_name}'. The PDF may be corrupted or malformed."
            ) from exc

        try:
            if getattr(doc, "needs_pass", False):
                raise PdfValidationError(
                    f"'{safe_name}' is password-protected or encrypted. "
                    "Please remove password protection and upload again."
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise EmptyPdfError(
                    f"'{safe_name}' contains 0 pages and has no extractable content."
                )

            extracted_pages: List[ExtractedPage] = []
            scanned_page_numbers: List[int] = []
            total_images = 0
            total_characters = 0

            for index in range(total_pages):
                page_number = index + 1
                page = doc.load_page(index)
                raw_text = page.get_text("text") or ""
                cleaned_text = _normalize_page_text(raw_text)
                char_count = len(cleaned_text)
                image_count = len(page.get_images(full=True))

                total_images += image_count
                total_characters += char_count

                if char_count > 0:
                    extracted_pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=cleaned_text,
                            char_count=char_count,
                            image_count=image_count,
                        )
                    )

                if char_count < _MIN_SEARCHABLE_CHARS_PER_PAGE and image_count > 0:
                    scanned_page_numbers.append(page_number)

            if total_characters < _MIN_TOTAL_SEARCHABLE_CHARS:
                if total_images > 0:
                    raise ScannedPdfError(
                        f"'{safe_name}' appears to be a scanned or image-only PDF "
                        f"({total_pages} page(s), {total_images} embedded image(s), "
                        "no searchable text layer detected). "
                        "OCR (Optical Character Recognition) is required before DocuPilot can index this file."
                    )
                raise EmptyPdfError(
                    f"'{safe_name}' contains no extractable text or images across its {total_pages} page(s)."
                )

            warnings: List[str] = []
            if scanned_page_numbers:
                pages_str = ", ".join(str(p) for p in scanned_page_numbers[:10])
                suffix = "..." if len(scanned_page_numbers) > 10 else ""
                warnings.append(
                    f"Pages [{pages_str}{suffix}] contain images with minimal searchable text "
                    "and may require OCR for complete coverage."
                )

            logger.info(
                "Extracted %d chars across %d/%d pages from '%s' (warnings=%d)",
                total_characters,
                len(extracted_pages),
                total_pages,
                safe_name,
                len(warnings),
            )

            return PdfExtractionResult(
                filename=safe_name,
                total_pages=total_pages,
                extracted_pages=extracted_pages,
                total_characters=total_characters,
                scanned_page_numbers=scanned_page_numbers,
                warnings=warnings,
            )
        finally:
            doc.close()
