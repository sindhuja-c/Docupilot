"""Page-preserving text chunking using LangChain text splitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.pdf_processor import PdfExtractionResult


@dataclass(frozen=True)
class DocumentChunk:
    """Single text chunk paired with exact document and page provenance."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    upload_date: str

    def to_metadata(self) -> dict:
        """Convert chunk metadata into ChromaDB-compatible flat types."""
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": int(self.page_number),
            "chunk_index": int(self.chunk_index),
            "upload_date": self.upload_date,
        }


class PageAwareTextSplitter:
    """Splits extracted PDF pages into overlapping chunks while preserving page numbers."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    def split_extraction(
        self,
        extraction: PdfExtractionResult,
        document_id: str,
        upload_date: str,
    ) -> List[DocumentChunk]:
        """Split each extracted page into chunks so page citations stay exact."""
        chunks: List[DocumentChunk] = []
        global_index = 0

        for page in extraction.extracted_pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            pieces = self._splitter.split_text(page_text)
            for piece in pieces:
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue
                chunk_id = f"{document_id}_p{page.page_number}_c{global_index}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        filename=extraction.filename,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        text=cleaned_piece,
                        upload_date=upload_date,
                    )
                )
                global_index += 1

        return chunks
