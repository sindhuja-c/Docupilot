"""AI Q&A chat endpoints (standard + streaming) backed by grounded RAG retrieval and Gemini."""

from __future__ import annotations

import json
from typing import Iterator
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from backend.dependencies import ServiceContainer, get_container
from backend.models import ChatRequest, ChatResponse, CitationItem
from services.embedding_service import EmbeddingServiceError
from services.gemini_service import (
    ChatTurn,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiServiceError,
)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
def chat_with_documents(
    payload: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> ChatResponse:
    """Answer a question grounded strictly in uploaded PDF documents."""
    top_k = payload.top_k or container.settings.top_k_results
    history = [ChatTurn(role=msg.role, content=msg.content) for msg in payload.history]

    try:
        result = container.rag_pipeline.answer_question(
            question=payload.question,
            history=history,
            document_ids=payload.document_ids,
            top_k=top_k,
            model=payload.model,
        )
        return ChatResponse(
            answer=result.answer,
            citations=[
                CitationItem(
                    document_id=c.document_id,
                    filename=c.filename,
                    page_number=c.page_number,
                    excerpt=c.excerpt,
                    score=c.score,
                )
                for c in result.citations
            ],
            grounded_evidence_found=result.grounded_evidence_found,
            model_used=result.model_used,
            retrieved_count=result.retrieved_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except (GeminiServiceError, EmbeddingServiceError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/stream")
def stream_chat_with_documents(
    payload: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    """Stream grounded AI Q&A tokens and final citations as newline-delimited JSON."""
    top_k = payload.top_k or container.settings.top_k_results
    history = [ChatTurn(role=msg.role, content=msg.content) for msg in payload.history]

    def _event_stream() -> Iterator[str]:
        try:
            for event in container.rag_pipeline.stream_answer(
                question=payload.question,
                history=history,
                document_ids=payload.document_ids,
                top_k=top_k,
                model=payload.model,
            ):
                yield json.dumps(event) + "\n"
        except (
            ValueError,
            GeminiConfigurationError,
            GeminiRateLimitError,
            GeminiServiceError,
            EmbeddingServiceError,
        ) as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "detail": f"Unexpected error: {exc}"}) + "\n"

    return StreamingResponse(_event_stream(), media_type="application/x-ndjson")
