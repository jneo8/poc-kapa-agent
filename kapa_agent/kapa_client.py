"""Thin async HTTP client for the kapa.ai API.

Wraps the two endpoints the agent needs:

* Retrieval  -- POST /query/v1/projects/{project_id}/retrieval/
    Semantic search over ingested sources, no LLM generation. Returns the most
    relevant chunks. This is what kapa recommends as agent context.
* Chat       -- POST /query/v1/projects/{project_id}/chat/
    Full RAG: kapa runs its own LLM and returns a finished answer plus the
    sources it used.

Docs: https://docs.kapa.ai/api/overview
Auth: an ``X-API-KEY`` header. Keep the key server-side only.
"""

import logging
from typing import Any

import httpx

from kapa_agent.config import KapaConfig

logger = logging.getLogger(__name__)


class KapaClient:
    """Async client for kapa.ai query endpoints."""

    def __init__(self, config: KapaConfig, timeout: float = 60.0) -> None:
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers={
                'X-API-KEY': config.api_key,
                'Content-Type': 'application/json',
            },
            timeout=timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> 'KapaClient':
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _base_body(self, query: str) -> dict[str, Any]:
        body: dict[str, Any] = {'query': query}
        if self._config.integration_id:
            body['integration_id'] = self._config.integration_id
        return body

    async def retrieval(self, query: str) -> dict[str, Any]:
        """Semantic retrieval: return relevant source chunks for ``query``."""
        path = f'/query/v1/projects/{self._config.project_id}/retrieval/'
        resp = await self._client.post(path, json=self._base_body(query))
        resp.raise_for_status()
        return resp.json()

    async def chat(self, query: str, user_email: str = '') -> dict[str, Any]:
        """Ask kapa to generate a full RAG answer for ``query``."""
        path = f'/query/v1/projects/{self._config.project_id}/chat/'
        body = self._base_body(query)
        if user_email:
            body['user'] = {'email': user_email}
        resp = await self._client.post(path, json=body)
        resp.raise_for_status()
        return resp.json()
