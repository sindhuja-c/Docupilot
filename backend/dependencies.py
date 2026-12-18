"""Dependency container wiring backend services together cleanly."""

from __future__ import annotations

from dataclasses import dataclass
import threading

from backend.config import Settings, get_settings
from services.activity_service import ActivityService
from services.document_service import DocumentService
from services.embedding_service import EmbedderProtocol, SentenceTransformerEmbeddingService
from services.gemini_service import GeminiService, LLMProtocol
from services.pdf_processor import PdfProcessor
from services.rag_pipeline import RAGPipeline
from services.text_splitter import PageAwareTextSplitter
from services.vector_store import ChromaVectorStore


@dataclass
class ServiceContainer:
    """Holds initialized core services for request handling and testing."""

    settings: Settings
    pdf_processor: PdfProcessor
    text_splitter: PageAwareTextSplitter
    embedding_service: EmbedderProtocol
    vector_store: ChromaVectorStore
    activity_service: ActivityService
    document_service: DocumentService
    gemini_service: LLMProtocol
    rag_pipeline: RAGPipeline

    def apply_runtime_settings(self) -> None:
        """Synchronize live mutable settings into dependent services."""
        self.pdf_processor.max_upload_size_bytes = self.settings.max_upload_size_bytes
        self.text_splitter = PageAwareTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.document_service.text_splitter = self.text_splitter


_container: ServiceContainer | None = None
_container_lock = threading.Lock()


def build_container(
    settings: Settings | None = None,
    embedding_service: EmbedderProtocol | None = None,
    llm_service: LLMProtocol | None = None,
) -> ServiceContainer:
    """Construct a complete ServiceContainer with optional test overrides."""
    active_settings = settings or get_settings()
    active_settings.ensure_directories()

    pdf_processor = PdfProcessor(max_upload_size_bytes=active_settings.max_upload_size_bytes)
    text_splitter = PageAwareTextSplitter(
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    embedder = embedding_service or SentenceTransformerEmbeddingService(
        model_name=active_settings.embedding_model
    )
    vector_store = ChromaVectorStore(
        persist_directory=active_settings.chroma_dir,
        collection_name=active_settings.chroma_collection_name,
    )
    activity_service = ActivityService(log_file=active_settings.activity_file_path)
    document_service = DocumentService(
        uploads_dir=active_settings.uploads_dir,
        metadata_file=active_settings.metadata_file_path,
        pdf_processor=pdf_processor,
        text_splitter=text_splitter,
        embedding_service=embedder,
        vector_store=vector_store,
        activity_service=activity_service,
    )
    gemini_svc = llm_service or GeminiService(settings_provider=get_settings)
    rag_pipeline = RAGPipeline(
        document_service=document_service,
        embedding_service=embedder,
        vector_store=vector_store,
        llm_service=gemini_svc,
        activity_service=activity_service,
    )

    container = ServiceContainer(
        settings=active_settings,
        pdf_processor=pdf_processor,
        text_splitter=text_splitter,
        embedding_service=embedder,
        vector_store=vector_store,
        activity_service=activity_service,
        document_service=document_service,
        gemini_service=gemini_svc,
        rag_pipeline=rag_pipeline,
    )
    rag_pipeline._similarity_threshold_provider = lambda: container.settings.similarity_threshold
    return container


def get_container() -> ServiceContainer:
    """Return the singleton ServiceContainer instance."""
    global _container
    if _container is None:
        with _container_lock:
            if _container is None:
                _container = build_container()
    return _container


def set_container(container: ServiceContainer | None) -> None:
    """Override or reset the global ServiceContainer (primarily for tests)."""
    global _container
    with _container_lock:
        _container = container
