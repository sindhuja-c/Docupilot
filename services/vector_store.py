"""Persistent ChromaDB vector store wrapper with metadata filtering and safe deletion."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb

from services.text_splitter import DocumentChunk

logger = logging.getLogger("docupilot.vector_store")


class VectorStoreError(Exception):
    """Raised when vector storage or retrieval fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned from vector or keyword retrieval."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float


def _build_where_filter(document_ids: Optional[Sequence[str]]) -> Optional[Dict[str, Any]]:
    if not document_ids:
        return None
    unique_ids = list(dict.fromkeys(doc_id for doc_id in document_ids if doc_id))
    if not unique_ids:
        return None
    if len(unique_ids) == 1:
        return {"document_id": unique_ids[0]}
    return {"document_id": {"$in": unique_ids}}


class ChromaVectorStore:
    """Manages persistent embeddings and metadata in ChromaDB."""

    def __init__(
        self,
        persist_directory: Path | str,
        collection_name: str = "docupilot_chunks",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            logger.exception("Failed to initialize ChromaDB at %s", self.persist_directory)
            raise VectorStoreError(f"Failed to initialize ChromaDB: {exc}") from exc

    def count(self) -> int:
        """Return total number of stored vector chunks."""
        return int(self._collection.count())

    def inspect_collection(self, limit: int = 50) -> Dict[str, Any]:
        """Return a human-readable summary and sample rows from ChromaDB."""
        total = self.count()
        if total == 0:
            return {
                "collection_name": self.collection_name,
                "persist_directory": str(self.persist_directory),
                "total_vectors": 0,
                "documents_summary": [],
                "sample_records": [],
            }

        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        by_doc: Dict[str, Dict[str, Any]] = {}
        records: List[Dict[str, Any]] = []

        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] or {}
            doc_id = str(meta.get("document_id", ""))
            filename = str(meta.get("filename", "Unknown"))
            page_num = int(meta.get("page_number", 1))
            chunk_idx = int(meta.get("chunk_index", 0))
            text = " ".join(str(docs[idx] or "").split())

            entry = by_doc.setdefault(
                doc_id,
                {"document_id": doc_id, "filename": filename, "vectors": 0, "pages": set()},
            )
            entry["vectors"] += 1
            entry["pages"].add(page_num)

            records.append(
                {
                    "chunk_id": chunk_id,
                    "filename": filename,
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "text_preview": text[:220] + ("..." if len(text) > 220 else ""),
                }
            )

        records.sort(key=lambda r: (r["filename"].lower(), r["page_number"], r["chunk_index"]))
        doc_summary = [
            {
                "filename": v["filename"],
                "document_id": v["document_id"],
                "vectors": v["vectors"],
                "pages_indexed": len(v["pages"]),
            }
            for v in sorted(by_doc.values(), key=lambda x: x["filename"].lower())
        ]

        return {
            "collection_name": self.collection_name,
            "persist_directory": str(self.persist_directory),
            "total_vectors": total,
            "documents_summary": doc_summary,
            "sample_records": records[: max(1, limit)],
        }

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 128,
    ) -> int:
        """Store or update chunks and embeddings in ChromaDB in safe batches."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk count does not match embedding count.")

        try:
            total = len(chunks)
            for start in range(0, total, batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embeddings = embeddings[start : start + batch_size]
                self._collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch_chunks],
                    embeddings=[list(vec) for vec in batch_embeddings],
                    documents=[chunk.text for chunk in batch_chunks],
                    metadatas=[chunk.to_metadata() for chunk in batch_chunks],
                )
            logger.info("Upserted %d chunk(s) into Chroma collection '%s'.", total, self.collection_name)
            return total
        except Exception as exc:
            logger.exception("ChromaDB upsert failed")
            raise VectorStoreError(f"Failed to save document vectors: {exc}") from exc

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        document_ids: Optional[Sequence[str]] = None,
    ) -> List[RetrievedChunk]:
        """Run semantic nearest-neighbor retrieval with optional document filtering."""
        total_vectors = self.count()
        if total_vectors == 0:
            return []

        where_filter = _build_where_filter(document_ids)
        try:
            if where_filter is not None:
                matching = self._collection.get(where=where_filter, include=[])
                available_count = len(matching.get("ids") or [])
            else:
                available_count = total_vectors

            if available_count == 0:
                return []

            n_results = max(1, min(int(top_k), available_count))
            results = self._collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("ChromaDB query failed")
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] or {}
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            similarity = max(0.0, min(1.0, 1.0 - distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "Unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(docs[idx] or ""),
                    score=round(similarity, 4),
                )
            )

        return retrieved

    def get_document_chunks(self, document_id: str) -> List[RetrievedChunk]:
        """Return all stored chunks for a document sorted by page and chunk order."""
        if not document_id:
            return []
        try:
            results = self._collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.exception("Failed to fetch chunks for document '%s'", document_id)
            raise VectorStoreError(f"Failed to retrieve document chunks: {exc}") from exc

        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []

        chunks = [
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=str((metas[idx] or {}).get("document_id", document_id)),
                filename=str((metas[idx] or {}).get("filename", "Unknown")),
                page_number=int((metas[idx] or {}).get("page_number", 1)),
                chunk_index=int((metas[idx] or {}).get("chunk_index", 0)),
                text=str(docs[idx] or ""),
                score=1.0,
            )
            for idx, chunk_id in enumerate(ids)
        ]
        chunks.sort(key=lambda item: (item.page_number, item.chunk_index))
        return chunks

    def keyword_search(
        self,
        query_text: str,
        document_ids: Optional[Sequence[str]] = None,
        limit: int = 20,
    ) -> List[RetrievedChunk]:
        """Perform case-insensitive keyword matching across indexed chunks."""
        needle = (query_text or "").strip().lower()
        if not needle or self.count() == 0:
            return []

        where_filter = _build_where_filter(document_ids)
        try:
            results = self._collection.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.exception("Keyword search failed")
            raise VectorStoreError(f"Document keyword search failed: {exc}") from exc

        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        terms = [t for t in needle.split() if t]

        matches: List[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            text = str(docs[idx] or "")
            lower_text = text.lower()
            if needle in lower_text:
                score = 1.0
            else:
                term_hits = sum(1 for t in terms if t in lower_text)
                if term_hits == 0:
                    continue
                score = round(term_hits / max(len(terms), 1) * 0.85, 4)

            meta = metas[idx] or {}
            matches.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "Unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    score=score,
                )
            )

        matches.sort(key=lambda item: (-item.score, item.filename.lower(), item.page_number, item.chunk_index))
        return matches[:limit]

    def delete_document(self, document_id: str) -> int:
        """Delete all vectors belonging to the given document_id."""
        if not document_id or self.count() == 0:
            return 0
        try:
            existing = self._collection.get(where={"document_id": document_id}, include=[])
            existing_ids = existing.get("ids") or []
            if not existing_ids:
                return 0
            self._collection.delete(where={"document_id": document_id})
            logger.info("Deleted %d vector(s) for document '%s'.", len(existing_ids), document_id)
            return len(existing_ids)
        except Exception as exc:
            logger.exception("Failed deleting vectors for document '%s'", document_id)
            raise VectorStoreError(f"Failed to delete document vectors: {exc}") from exc
