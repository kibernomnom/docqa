"""Minimal client for OpenAI-compatible chat and embedding endpoints."""

import asyncio
import math

import httpx

from app.config import Settings

RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout, connect=10), transport=transport
        )

    async def close(self) -> None:
        await self.http.aclose()

    async def _post(self, url: str, key: str, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        error = "no attempts made"
        for attempt in range(3):
            try:
                response = await self.http.post(url, json=payload, headers=headers)
                if response.status_code not in RETRY_STATUS:
                    response.raise_for_status()
                    return response.json()
                error = f"HTTP {response.status_code}"
            except httpx.ReadTimeout as exc:
                # A slow generation will not get faster on retry.
                raise LLMError("model request timed out") from exc
            except httpx.TransportError as exc:
                error = type(exc).__name__
            except (httpx.HTTPStatusError, ValueError) as exc:
                raise LLMError(f"model request failed: {exc}") from exc
            if attempt < 2:
                await asyncio.sleep(2**attempt)
        raise LLMError(f"model unavailable: {error}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        s = self.settings
        data = await self._post(
            f"{s.embed_base_url}/embeddings",
            s.embed_api_key,
            {"model": s.embed_model, "input": texts},
        )
        try:
            vectors = [item["embedding"] for item in sorted(data["data"], key=lambda i: i["index"])]
            valid = len(vectors) == len(texts) and all(
                len(v) == s.embed_dim and all(math.isfinite(x) for x in v) for v in vectors
            )
        except (KeyError, TypeError) as exc:
            raise LLMError("unexpected embeddings response") from exc
        if not valid:
            raise LLMError(f"embeddings do not match EMBED_DIM={s.embed_dim}")
        return vectors

    async def chat(self, system: str, user: str) -> str:
        s = self.settings
        data = await self._post(
            f"{s.llm_base_url}/chat/completions",
            s.llm_api_key,
            {
                "model": s.llm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected chat response") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("model returned an empty answer")
        return answer.strip()
