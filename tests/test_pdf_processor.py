"""Unit tests for PDF validation, page extraction, and OCR/corruption handling."""

from __future__ import annotations

import pytest

from services.pdf_processor import (
    EmptyPdfError,
    PdfProcessor,
    PdfValidationError,
    ScannedPdfError,
    sanitize_filename,
)
from tests.conftest import (
    make_blank_pdf_bytes,
    make_scanned_image_pdf_bytes,
    make_text_pdf_bytes,
)


def test_extract_multipage_preserves_page_numbers():
    pdf_bytes = make_text_pdf_bytes(
        [
            "Annual leave policy: employees receive 20 days of paid leave.",
            "Termination clause: either party may terminate with 30 days written notice.",
        ]
    )
    processor = PdfProcessor()
    result = processor.extract_text("Employee_Handbook.pdf", pdf_bytes)

    assert result.filename == "Employee_Handbook.pdf"
    assert result.total_pages == 2
    assert len(result.extracted_pages) == 2
    assert result.extracted_pages[0].page_number == 1
    assert "20 days of paid leave" in result.extracted_pages[0].text
    assert result.extracted_pages[1].page_number == 2
    assert "30 days written notice" in result.extracted_pages[1].text


def test_rejects_non_pdf_extension():
    processor = PdfProcessor()
    with pytest.raises(PdfValidationError, match="Only PDF"):
        processor.extract_text("notes.txt", b"%PDF-1.4 fake")


def test_rejects_empty_file_bytes():
    processor = PdfProcessor()
    with pytest.raises(PdfValidationError, match="0 bytes"):
        processor.extract_text("empty.pdf", b"")


def test_rejects_oversized_pdf():
    processor = PdfProcessor(max_upload_size_bytes=100)
    pdf_bytes = make_text_pdf_bytes(["Some text that makes the PDF larger than 100 bytes."])
    with pytest.raises(PdfValidationError, match="exceeds the maximum allowed size"):
        processor.extract_text("large.pdf", pdf_bytes)


def test_rejects_corrupted_pdf_bytes():
    processor = PdfProcessor()
    with pytest.raises(PdfValidationError, match="corrupted or malformed"):
        processor.extract_text("broken.pdf", b"%PDF-1.4\nnot-a-valid-pdf-body")


def test_rejects_blank_pdf_with_empty_error():
    processor = PdfProcessor()
    blank_bytes = make_blank_pdf_bytes(page_count=2)
    with pytest.raises(EmptyPdfError, match="no extractable text or images"):
        processor.extract_text("blank.pdf", blank_bytes)


def test_detects_scanned_image_pdf_requiring_ocr():
    processor = PdfProcessor()
    scanned_bytes = make_scanned_image_pdf_bytes()
    with pytest.raises(ScannedPdfError, match="OCR"):
        processor.extract_text("scanned_scan.pdf", scanned_bytes)


def test_sanitize_filename_strips_path_traversal():
    assert sanitize_filename("../../secret/My Contract!.pdf") == "My Contract_.pdf"
