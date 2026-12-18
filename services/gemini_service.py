"""Google Gemini API integration using the official google-genai SDK."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Callable, Iterator, List, Optional, Protocol, Sequence, Tuple

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from backend.config import Settings, get_env_setup_instructions

logger = logging.getLogger("docupilot.gemini_service")


class GeminiServiceError(Exception):
    """Base exception for Gemini service errors."""


class GeminiConfigurationError(GeminiServiceError):
    """Raised when GEMINI_API_KEY is missing, placeholder, or invalid."""


class GeminiRateLimitError(GeminiServiceError):
    """Raised when Gemini API rate limits or quotas are exceeded."""


@dataclass(frozen=True)
class ChatTurn:
    """Normalized chat history turn."""

    role: str  # "user" or "assistant"
    content: str


class LLMProtocol(Protocol):
    """Protocol for LLM text generation (used for dependency injection and testing)."""

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        history: Optional[Sequence[ChatTurn]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Tuple[str, str]:
        ...


def _sanitize_error_message(raw_message: str, api_key: str) -> str:
    msg = str(raw_message or "Unknown Gemini API error")
    if api_key and len(api_key) >= 8:
        msg = msg.replace(api_key, "***REDACTED***")
    return msg


class GeminiService:
    """Thread-safe wrapper around Google GenAI SDK with retries, fallbacks, and secret safety."""

    def __init__(self, settings_provider: Callable[[], Settings]) -> None:
        self._settings_provider = settings_provider
        self._client: Optional[genai.Client] = None
        self._client_key: str = ""

    def _get_client(self, settings: Settings) -> genai.Client:
        if not settings.is_gemini_configured():
            raise GeminiConfigurationError(get_env_setup_instructions())

        api_key = settings.gemini_api_key.strip()
        if self._client is None or self._client_key != api_key:
            self._client = genai.Client(api_key=api_key)
            self._client_key = api_key
        return self._client

    def list_available_models(self) -> List[str]:
        """Query Gemini API for available text-capable model names."""
        settings = self._settings_provider()
        client = self._get_client(settings)
        try:
            models: List[str] = []
            for model in client.models.list():
                name = getattr(model, "name", "") or ""
                short_name = name.replace("models/", "")
                if "gemini" in short_name.lower() and "embedding" not in short_name.lower():
                    models.append(short_name)
            return sorted(set(models))
        except genai_errors.APIError as exc:
            safe_msg = _sanitize_error_message(exc.message or str(exc), settings.gemini_api_key)
            if getattr(exc, "code", None) in (401, 403):
                raise GeminiConfigurationError(
                    "Google Gemini API key was rejected. Check GEMINI_API_KEY in .env."
                ) from exc
            raise GeminiServiceError(f"Could not list Gemini models: {safe_msg}") from exc
        except Exception as exc:
            safe_msg = _sanitize_error_message(str(exc), settings.gemini_api_key)
            raise GeminiServiceError(f"Could not connect to Gemini API: {safe_msg}") from exc

    def _build_request_payload(
        self,
        settings: Settings,
        system_instruction: str,
        user_prompt: str,
        history: Optional[Sequence[ChatTurn]] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Tuple[List[types.Content], types.GenerateContentConfig]:
        active_temp = settings.gemini_temperature if temperature is None else float(temperature)
        contents: List[types.Content] = []
        if history:
            for turn in history[-10:]:
                text = (turn.content or "").strip()
                if not text:
                    continue
                sdk_role = "model" if turn.role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=sdk_role,
                        parts=[types.Part.from_text(text=text)],
                    )
                )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_prompt)],
            )
        )

        config_kwargs = {
            "system_instruction": system_instruction,
            "temperature": active_temp,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**config_kwargs)
        return contents, config

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        history: Optional[Sequence[ChatTurn]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Tuple[str, str]:
        """Generate grounded text via Gemini with model fallback and rate-limit retry."""
        settings = self._settings_provider()
        client = self._get_client(settings)

        primary_model = (model or settings.gemini_model).strip()
        candidates = list(dict.fromkeys([primary_model, *settings.fallback_models_list]))
        contents, config = self._build_request_payload(
            settings=settings,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            history=history,
            temperature=temperature,
            json_mode=json_mode,
        )

        last_error: Optional[Exception] = None

        for candidate_model in candidates:
            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=config,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if not text:
                        raise GeminiServiceError(
                            f"Gemini model '{candidate_model}' returned an empty response."
                        )
                    return text, candidate_model

                except genai_errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    safe_msg = _sanitize_error_message(
                        getattr(exc, "message", "") or str(exc),
                        settings.gemini_api_key,
                    )
                    lower_msg = safe_msg.lower()

                    if code in (401, 403) or "api key not valid" in lower_msg or "permission" in lower_msg:
                        raise GeminiConfigurationError(
                            "Your Gemini API key was rejected (authentication failed). "
                            "Please verify GEMINI_API_KEY in your .env file."
                        ) from exc

                    if code == 404 or "not found" in lower_msg or "not supported" in lower_msg:
                        logger.warning(
                            "Model '%s' unavailable (code=%s); trying fallback model if available.",
                            candidate_model,
                            code,
                        )
                        last_error = GeminiServiceError(
                            f"Model '{candidate_model}' unavailable: {safe_msg}"
                        )
                        break

                    if code in (429, 503) or "resource_exhausted" in lower_msg or "rate" in lower_msg:
                        if attempt < 2:
                            delay = 1.5 * (2**attempt)
                            logger.warning(
                                "Gemini transient limit/unavailable (code=%s) on '%s'; retrying in %.1fs...",
                                code,
                                candidate_model,
                                delay,
                            )
                            time.sleep(delay)
                            continue
                        last_error = GeminiRateLimitError(
                            "Gemini API rate limit or temporary capacity limit reached. "
                            "Please wait a moment and try again."
                        )
                        if code == 429:
                            raise last_error from exc
                        break

                    logger.error("Gemini API error (code=%s, model=%s): %s", code, candidate_model, safe_msg)
                    raise GeminiServiceError(f"Gemini API error: {safe_msg}") from exc

                except GeminiServiceError:
                    raise
                except Exception as exc:
                    safe_msg = _sanitize_error_message(str(exc), settings.gemini_api_key)
                    logger.exception("Unexpected Gemini client error on model '%s'", candidate_model)
                    raise GeminiServiceError(
                        f"Failed to communicate with Google Gemini API: {safe_msg}"
                    ) from exc

        if last_error is not None:
            raise last_error
        raise GeminiServiceError("No Gemini model succeeded for this request.")

    def stream_text(
        self,
        system_instruction: str,
        user_prompt: str,
        history: Optional[Sequence[ChatTurn]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[Tuple[str, str]]:
        """Stream grounded text chunks via Gemini with model fallback."""
        settings = self._settings_provider()
        client = self._get_client(settings)

        primary_model = (model or settings.gemini_model).strip()
        candidates = list(dict.fromkeys([primary_model, *settings.fallback_models_list]))
        contents, config = self._build_request_payload(
            settings=settings,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            history=history,
            temperature=temperature,
            json_mode=False,
        )

        last_error: Optional[Exception] = None

        for candidate_model in candidates:
            emitted_any = False
            try:
                stream = client.models.generate_content_stream(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
                for chunk in stream:
                    delta = getattr(chunk, "text", None) or ""
                    if delta:
                        emitted_any = True
                        yield delta, candidate_model
                if emitted_any:
                    return
                raise GeminiServiceError(
                    f"Gemini model '{candidate_model}' returned an empty stream."
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                safe_msg = _sanitize_error_message(
                    getattr(exc, "message", "") or str(exc),
                    settings.gemini_api_key,
                )
                lower_msg = safe_msg.lower()
                if code in (401, 403) or "api key not valid" in lower_msg or "permission" in lower_msg:
                    raise GeminiConfigurationError(
                        "Your Gemini API key was rejected (authentication failed). "
                        "Please verify GEMINI_API_KEY in your .env file."
                    ) from exc
                if not emitted_any and (code == 404 or "not found" in lower_msg or "not supported" in lower_msg):
                    last_error = GeminiServiceError(f"Model '{candidate_model}' unavailable: {safe_msg}")
                    continue
                if code in (429, 503) or "resource_exhausted" in lower_msg:
                    raise GeminiRateLimitError(
                        "Gemini API rate limit or temporary capacity limit reached. Please wait a moment and try again."
                    ) from exc
                raise GeminiServiceError(f"Gemini API error: {safe_msg}") from exc
            except GeminiServiceError:
                raise
            except Exception as exc:
                safe_msg = _sanitize_error_message(str(exc), settings.gemini_api_key)
                raise GeminiServiceError(f"Failed to stream from Google Gemini API: {safe_msg}") from exc

        if last_error is not None:
            raise last_error
        raise GeminiServiceError("No Gemini model succeeded for streaming.")
