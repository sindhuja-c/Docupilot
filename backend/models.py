"""Pydantic request and response schemas for DocuPilot REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    gemini_configured: bool
    masked_api_key: str
    gemini_model: str
    embedding_model: str
    vector_db_status: str = "connected"
    vector_count: int = 0
    total_documents: int
    total_chunks: int
    total_pages: int
    total_storage_mb: float = 0.0


class SettingsResponse(BaseModel):
    gemini_configured: bool
    masked_api_key: str
    gemini_model: str
    fallback_models: List[str]
    gemini_temperature: float
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    similarity_threshold: float
    max_upload_size_mb: int
    env_setup_instructions: str


class SettingsUpdateRequest(BaseModel):
    gemini_model: Optional[str] = Field(default=None, min_length=2, max_length=120)
    gemini_temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k_results: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=0.95)
    chunk_size: Optional[int] = Field(default=None, ge=200, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)
    max_upload_size_mb: Optional[int] = Field(default=None, ge=1, le=200)


class AvailableModelsResponse(BaseModel):
    models: List[str]
    active_model: str


class DocumentItem(BaseModel):
    document_id: str
    filename: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    character_count: int
    upload_date: str
    status: str
    message: str = ""
    warnings: List[str] = Field(default_factory=list)


class WorkspaceStats(BaseModel):
    total_documents: int
    total_pages: int
    total_chunks: int
    vector_count: int
    total_storage_bytes: int
    total_storage_mb: float


class ActivityItem(BaseModel):
    timestamp: str
    action: str
    target: str
    detail: str
    status: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentItem]
    stats: WorkspaceStats
    recent_activity: List[ActivityItem] = Field(default_factory=list)


class DocumentPagePreviewResponse(BaseModel):
    document_id: str
    filename: str
    page_number: int
    total_pages: int
    text: str
    image_base64: Optional[str] = None
    pdf_available: bool = True


class DocumentDetailResponse(BaseModel):
    document: DocumentItem
    pdf_available: bool
    chunk_preview: List[Dict[str, Any]] = Field(default_factory=list)


class UploadFileResult(BaseModel):
    filename: str
    status: str
    message: str
    warnings: List[str] = Field(default_factory=list)
    document: Optional[DocumentItem] = None


class UploadResponse(BaseModel):
    results: List[UploadFileResult]
    indexed_count: int
    duplicate_count: int
    failed_count: int


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
    message: str


class ChatMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatMessageInput] = Field(default_factory=list)
    document_ids: Optional[List[str]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    model: Optional[str] = None


class CitationItem(BaseModel):
    document_id: str
    filename: str
    page_number: int
    excerpt: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: List[CitationItem]
    grounded_evidence_found: bool
    model_used: str
    retrieved_count: int


class SummaryResponse(BaseModel):
    document_id: str
    filename: str
    summary: str
    pages_covered: int
    truncated: bool
    model_used: str


class CompareRequest(BaseModel):
    doc_a_id: str = Field(..., min_length=1)
    doc_b_id: str = Field(..., min_length=1)
    focus: Optional[str] = Field(default=None, max_length=500)


class CompareResponse(BaseModel):
    doc_a_id: str
    doc_a_filename: str
    doc_b_id: str
    doc_b_filename: str
    comparison: str
    model_used: str


class ExtractionResponse(BaseModel):
    document_id: str
    filename: str
    dates: List[Dict[str, Any]]
    names_and_entities: List[Dict[str, Any]]
    amounts_and_numbers: List[Dict[str, Any]]
    important_clauses: List[Dict[str, Any]]
    obligations_and_deadlines: List[Dict[str, Any]] = Field(default_factory=list)
    model_used: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    document_ids: Optional[List[str]] = None
    limit: int = Field(default=15, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    results: List[CitationItem]
    total_hits: int
