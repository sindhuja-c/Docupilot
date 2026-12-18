"""Local embedding service powered by Sentence Transformers."""

from __future__ import annotations

import logging
import threading
from typing import List, Protocol, Sequence

logger = logging.getLogger("docupilot.embedding_service")


class EmbeddingServiceError(Exception):
    """Raised when embedding model initialization or inference fails."""


class EmbedderProtocol(Protocol):
    """Minimal interface for embedding services (enables clean testing)."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...


class SentenceTransformerEmbeddingService:
    """Thread-safe lazy loader and encoder for Sentence Transformers models."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model '%s'...", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
                    logger.info("Embedding model '%s' loaded successfully.", self.model_name)
                except Exception as exc:
                    logger.exception("Failed to load embedding model '%s'", self.model_name)
                    raise EmbeddingServiceError(
                        f"Could not initialize embedding model '{self.model_name}': {exc}"
                    ) from exc
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate normalized dense vector embeddings for document chunks."""
        clean_texts = [t for t in texts if t is not None]
        if not clean_texts:
            return []
        try:
            model = self._get_model()
            vectors = model.encode(
                clean_texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return [vec.tolist() for vec in vectors]
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            logger.exception("Failed while encoding document chunks")
            raise EmbeddingServiceError(f"Failed to embed document chunks: {exc}") from exc

    def embed_query(self, text: str) -> List[float]:
        """Generate a normalized dense vector embedding for a single search query."""
        if not (text or "").strip():
            raise EmbeddingServiceError("Cannot embed an empty query.")
        vectors = self.embed_documents([text.strip()])
        return vectors[0]
