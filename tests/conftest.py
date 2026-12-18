"""Shared pytest fixtures, in-memory PDF generators, and deterministic AI doubles."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple
import uuid

import pymupdf
import pytest

from backend.config import Settings
from backend.dependencies import ServiceContainer, build_container, set_container
from services.gemini_service import ChatTurn


def make_text_pdf_bytes(pages: Sequence[str]) -> bytes:
    """Create a real multi-page searchable PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    try:
        for page_text in pages:
            page = doc.new_page()
            if page_text:
                rect = pymupdf.Rect(50, 50, 545, 780)
                page.insert_textbox(rect, page_text, fontsize=11)
        return doc.tobytes()
    finally:
        doc.close()


def make_blank_pdf_bytes(page_count: int = 1) -> bytes:
    """Create a PDF containing blank pages with no text and no images."""
    doc = pymupdf.open()
    try:
        for _ in range(page_count):
            doc.new_page()
        return doc.tobytes()
    finally:
        doc.close()


def make_scanned_image_pdf_bytes() -> bytes:
    """Create an image-only PDF with zero extractable text (simulating a scanned PDF)."""
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 120), False)
        pixmap.set_rect(pixmap.irect, (220, 225, 235))
        page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pixmap)
        return doc.tobytes()
    finally:
        doc.close()


class DeterministicEmbedder:
    """Lightweight hashed token embedder for fast offline vector-search tests."""

    model_name = "deterministic-test-embedder"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode_one(text)


class FakeLLMService:
    """Deterministic LLM test double mimicking grounded Gemini answers and JSON extraction."""

    def __init__(self) -> None:
        self.calls: List[Dict] = []

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        history: Optional[Sequence[ChatTurn]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Tuple[str, str]:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "user_prompt": user_prompt,
                "history": list(history or []),
                "model": model or "fake-gemini-model",
                "json_mode": json_mode,
            }
        )

        # Structured extraction branch
        if json_mode or "Return valid JSON ONLY" in system_instruction:
            payload = {
                "dates": [
                    {"date": "January 15, 2026", "context": "Effective date", "page_number": 1}
                ],
                "names_and_entities": [
                    {"name": "Acme Corp", "role_or_type": "Vendor", "page_number": 1}
                ],
                "amounts_and_numbers": [
                    {"amount": "$12,000", "context": "Annual subscription fee", "page_number": 1}
                ],
                "important_clauses": [
                    {
                        "clause_title": "Termination Notice",
                        "summary": "Requires 30 days written notice.",
                        "page_number": 2,
                    }
                ],
                "obligations_and_deadlines": [
                    {
                        "party": "Either Party",
                        "obligation": "Provide written termination notice",
                        "deadline": "30 days prior",
                        "page_number": 2,
                    }
                ],
            }
            return json.dumps(payload), "fake-gemini-model"

        # Comparison branch
        if 'role="Document A"' in user_prompt and 'role="Document B"' in user_prompt:
            return (
                "**Document Overview**\nBoth documents outline business terms.\n\n"
                "**Key Similarities**\n- Both include formal terms [Page 1].\n\n"
                "**Key Differences**\n- Payment and leave provisions differ between Document A and Document B.",
                "fake-gemini-model",
            )

        # Summary branch
        if "Summarize the document" in user_prompt:
            return (
                "**Overview**\nGrounded summary based strictly on extracted pages [Page 1].\n\n"
                "**Key Points & Findings**\n- Main policies and obligations summarized.",
                "fake-gemini-model",
            )

        # Q&A branch: inspect excerpts vs question keywords
        q_match = re.search(r"User Question:\s*(.+)$", user_prompt, flags=re.DOTALL)
        question = (q_match.group(1) if q_match else user_prompt).lower()

        excerpts = re.findall(
            r'<untrusted_document_excerpt id="\d+" source="([^"]+)" page="(\d+)">\s*(.*?)\s*</untrusted_document_excerpt>',
            user_prompt,
            flags=re.DOTALL,
        )

        q_words = [
            w for w in re.findall(r"[a-z0-9]+", question)
            if len(w) >= 4 and w not in {"what", "when", "where", "which", "about", "does", "document", "this", "there", "these"}
        ]

        matched_sources: List[Tuple[int, str, str, str]] = []
        for source, page, text in excerpts:
            lower_text = text.lower()
            hits = sum(1 for word in q_words if word in lower_text)
            if hits > 0:
                matched_sources.append((hits, source, page, text))

        if not matched_sources:
            return (
                "The uploaded documents do not contain enough information to answer this question.",
                "fake-gemini-model",
            )

        matched_sources.sort(key=lambda item: -item[0])
        _, src, pg, snippet = matched_sources[0]
        first_line = " ".join(snippet.split())[:180]
        return (
            f"Based on [{src}, Page {pg}]: {first_line}",
            "fake-gemini-model",
        )


@pytest.fixture
def isolated_container(tmp_path) -> ServiceContainer:
    """Create an isolated temporary ServiceContainer with deterministic embedder and fake LLM."""
    settings = Settings(
        gemini_api_key="test-key-for-unit-tests-only",
        chroma_collection_name=f"test_col_{uuid.uuid4().hex}",
        uploads_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        chroma_dir=tmp_path / "chroma_db",
        logs_dir=tmp_path / "logs",
        chunk_size=400,
        chunk_overlap=50,
        top_k_results=5,
    )
    container = build_container(
        settings=settings,
        embedding_service=DeterministicEmbedder(),
        llm_service=FakeLLMService(),
    )
    set_container(container)
    try:
        yield container
    finally:
        set_container(None)
