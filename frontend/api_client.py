"""HTTP API client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import requests


class BackendConnectionError(Exception):
    """Raised when the FastAPI backend cannot be reached."""


class BackendAPIError(Exception):
    """Raised when the FastAPI backend returns a 4xx or 5xx response."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class DocuPilotClient:
    """REST client wrapping all DocuPilot FastAPI endpoints."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()

    def _request(
        self,
        method: str,
        path: str,
        timeout: int = 60,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self._session.request(method=method, url=url, timeout=timeout, **kwargs)
        except requests.ConnectionError as exc:
            raise BackendConnectionError(
                f"Cannot reach DocuPilot backend at {self.base_url}. "
                "Start the backend server to reconnect."
            ) from exc
        except requests.Timeout as exc:
            raise BackendConnectionError(
                "The backend request timed out. Large documents can take a moment—please try again."
            ) from exc
        except requests.RequestException as exc:
            raise BackendConnectionError(f"Network error contacting backend: {exc}") from exc

        if response.status_code >= 400:
            detail = f"Backend returned HTTP {response.status_code}"
            try:
                payload = response.json()
                if isinstance(payload, dict) and payload.get("detail"):
                    detail = str(payload["detail"])
            except ValueError:
                if response.text:
                    detail = response.text[:500]
            raise BackendAPIError(status_code=response.status_code, detail=detail)

        try:
            return response.json()
        except ValueError as exc:
            raise BackendAPIError(
                status_code=response.status_code,
                detail="Backend returned an invalid JSON response.",
            ) from exc

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health", timeout=8)

    def get_settings(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health/settings", timeout=10)

    def update_settings(
        self,
        gemini_model: Optional[str] = None,
        gemini_temperature: Optional[float] = None,
        top_k_results: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        max_upload_size_mb: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if gemini_model is not None:
            payload["gemini_model"] = gemini_model
        if gemini_temperature is not None:
            payload["gemini_temperature"] = gemini_temperature
        if top_k_results is not None:
            payload["top_k_results"] = top_k_results
        if similarity_threshold is not None:
            payload["similarity_threshold"] = similarity_threshold
        if chunk_size is not None:
            payload["chunk_size"] = chunk_size
        if chunk_overlap is not None:
            payload["chunk_overlap"] = chunk_overlap
        if max_upload_size_mb is not None:
            payload["max_upload_size_mb"] = max_upload_size_mb
        return self._request("PUT", "/api/health/settings", json=payload, timeout=15)

    def reload_config(self) -> Dict[str, Any]:
        return self._request("POST", "/api/health/reload-config", timeout=10)

    def list_models(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health/models", timeout=20)

    def inspect_vector_db(self, limit: int = 50) -> Dict[str, Any]:
        return self._request("GET", f"/api/health/vector-db?limit={int(limit)}", timeout=15)

    def list_documents(self) -> Dict[str, Any]:
        return self._request("GET", "/api/documents", timeout=15)

    def get_document_details(self, document_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/api/documents/{document_id}/details", timeout=15)

    def get_document_page(self, document_id: str, page_number: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/documents/{document_id}/page/{page_number}", timeout=20)

    def upload_documents(self, files: Sequence[Tuple[str, bytes]]) -> Dict[str, Any]:
        multipart = [
            ("files", (name, content, "application/pdf"))
            for name, content in files
        ]
        return self._request("POST", "/api/upload", files=multipart, timeout=300)

    def reindex_document(self, document_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/documents/{document_id}/reindex", timeout=180)

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/api/documents/{document_id}", timeout=30)

    def search_documents(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        limit: int = 15,
    ) -> Dict[str, Any]:
        payload = {"query": query, "document_ids": document_ids, "limit": limit}
        return self._request("POST", "/api/documents/search", json=payload, timeout=30)

    def summarize_document(self, document_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/documents/{document_id}/summarize", timeout=120)

    def compare_documents(
        self,
        doc_a_id: str,
        doc_b_id: str,
        focus: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = {"doc_a_id": doc_a_id, "doc_b_id": doc_b_id, "focus": focus}
        return self._request("POST", "/api/documents/compare", json=payload, timeout=120)

    def extract_key_info(self, document_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/documents/{document_id}/extract", timeout=120)

    def chat(
        self,
        question: str,
        history: List[Dict[str, str]],
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "question": question,
            "history": history,
            "document_ids": document_ids,
        }
        if top_k is not None:
            payload["top_k"] = top_k
        return self._request("POST", "/api/chat", json=payload, timeout=120)

    def stream_chat(
        self,
        question: str,
        history: List[Dict[str, str]],
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream NDJSON events from `/api/chat/stream`."""
        url = f"{self.base_url}/api/chat/stream"
        payload: Dict[str, Any] = {
            "question": question,
            "history": history,
            "document_ids": document_ids,
        }
        if top_k is not None:
            payload["top_k"] = top_k

        try:
            with self._session.post(url, json=payload, stream=True, timeout=120) as response:
                if response.status_code >= 400:
                    raise BackendAPIError(
                        status_code=response.status_code,
                        detail=f"Backend returned HTTP {response.status_code}",
                    )
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        yield json.loads(line)
        except requests.ConnectionError as exc:
            raise BackendConnectionError(
                f"Cannot reach DocuPilot backend at {self.base_url}."
            ) from exc
        except requests.Timeout as exc:
            raise BackendConnectionError("Streaming response timed out.") from exc
        except requests.RequestException as exc:
            raise BackendConnectionError(f"Network error contacting backend: {exc}") from exc
