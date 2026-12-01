"""Gemini LLM provider using direct async HTTP calls via httpx."""

import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from gtm_copilot.config import DEFAULT_GEMINI_MODEL, GEMINI_API_KEY, sanitize_api_key
from gtm_copilot.llm.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """LLM provider implementation for Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
        client: Optional[httpx.AsyncClient] = None,
    ):
        """Initialize GeminiProvider.

        Args:
            api_key: Google Gemini API key. Defaults to GEMINI_API_KEY from environment.
            model: Model identifier (e.g. 'gemini-3.5-flash').
            base_url: Base endpoint URL for Gemini API.
            timeout: Request timeout in seconds.
            client: Optional httpx.AsyncClient instance for testing/dependency injection.
        """
        raw_key = api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or "")
        self.api_key = sanitize_api_key(raw_key)
        self.model = (model or DEFAULT_GEMINI_MODEL).strip().strip("'\"")
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").strip().rstrip("/")
        self.timeout = timeout
        self._client = client

    async def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Send generation request to Google Gemini API."""
        raw_key = self.api_key if self.api_key else (os.getenv("GEMINI_API_KEY") or "")
        resolved_key = sanitize_api_key(raw_key)
        if not resolved_key:
            raise ValueError(
                "Gemini API key is missing. Set GEMINI_API_KEY environment variable or pass api_key."
            )
        self.api_key = resolved_key

        payload: Dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": kwargs.get("temperature", 0.1),
            },
        }

        if system:
            payload["system_instruction"] = {
                "parts": [{"text": system}]
            }

        # Merge additional generation parameters
        if "max_output_tokens" in kwargs:
            payload["generationConfig"]["maxOutputTokens"] = kwargs["max_output_tokens"]
        if "top_p" in kwargs:
            payload["generationConfig"]["topP"] = kwargs["top_p"]

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        }

        current_model = (self.model or DEFAULT_GEMINI_MODEL).strip().strip("'\"")
        url = f"{self.base_url}/models/{current_model}:generateContent"

        max_attempts = 3
        response = None
        t_start = time.perf_counter()

        for attempt in range(1, max_attempts + 1):
            if self._client is not None:
                response = await self._client.post(url, json=payload, headers=headers, timeout=self.timeout)
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, json=payload, headers=headers)

            if response.status_code == 200:
                break

            # On 401 (Unauthorized / Invalid API Key), fail immediately with a clear diagnostic error
            if response.status_code == 401:
                err_msg = "Gemini rejected the API key. Check GEMINI_API_KEY on the server"
                logger.error("Gemini API 401 Unauthorized: %s", err_msg)
                raise RuntimeError(err_msg)

            # On 429 (quota exceeded), do NOT retry; fail immediately with a clear message
            if response.status_code == 429:
                err_msg = "Gemini API daily quota exceeded for this model. Try again later or switch models."
                logger.error("Gemini API 429 Quota Exceeded: %s (%s)", err_msg, response.text)
                raise RuntimeError(f"Gemini API request failed (429): {err_msg}")

            # On 503 (UNAVAILABLE / high demand) and transient 5xx errors: retry with failover
            if response.status_code in (500, 502, 503) and attempt < max_attempts:
                # Fail over to gemini-3.6-flash if 3.5-flash experiences capacity spikes
                if current_model == "gemini-3.5-flash":
                    current_model = "gemini-3.6-flash"
                    url = f"{self.base_url}/models/{current_model}:generateContent"
                    logger.info("Failing over to %s due to HTTP %d", current_model, response.status_code)

                retry_delay = 1.0 * attempt
                logger.warning(
                    "Gemini API transient server error (%d). Retrying in %.1fs (attempt %d/%d)...",
                    response.status_code,
                    retry_delay,
                    attempt,
                    max_attempts,
                )
                await asyncio.sleep(retry_delay)
                continue

            # Non-retryable error or exhausted attempts
            logger.error("Gemini API error %d: %s", response.status_code, response.text)
            raise RuntimeError(f"Gemini API request failed ({response.status_code}): {response.text}")

        latency = time.perf_counter() - t_start
        data = response.json()
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                raise ValueError(f"No candidates returned by Gemini API: {data}")
            candidate = candidates[0]
            parts = candidate["content"]["parts"]
            non_thought_texts = [p["text"] for p in parts if not p.get("thought") and "text" in p]
            if non_thought_texts:
                text = "".join(non_thought_texts)
            else:
                all_texts = [p["text"] for p in parts if "text" in p]
                if not all_texts:
                    raise KeyError("text")
                text = "".join(all_texts)

            finish_reason: Optional[str] = candidate.get("finishReason")
            model_version: Optional[str] = data.get("modelVersion")

            # Extract token usage from Gemini usageMetadata (top-level field)
            # Include thoughtsTokenCount in completion_tokens so cost/token telemetry
            # accurately accounts for reasoning tokens billed at output rate.
            usage = data.get("usageMetadata", {})
            prompt_tokens: Optional[int] = usage.get("promptTokenCount")
            candidates_tokens: Optional[int] = usage.get("candidatesTokenCount")
            thoughts_tokens: Optional[int] = usage.get("thoughtsTokenCount")

            if candidates_tokens is not None:
                completion_tokens: Optional[int] = candidates_tokens + (thoughts_tokens or 0)
            elif thoughts_tokens is not None:
                completion_tokens = thoughts_tokens
            else:
                completion_tokens = None

            total_tokens: Optional[int] = usage.get("totalTokenCount")

            return LLMResponse(
                text,
                latency_seconds=latency,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                thoughts_tokens=thoughts_tokens,
                finish_reason=finish_reason,
                model_version=model_version,
            )
        except (KeyError, IndexError) as e:
            raise ValueError(f"Unexpected response format from Gemini API: {data}") from e
