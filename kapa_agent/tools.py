"""kapa.ai tools exposed to the agent.

Mirrors ein-agent's UTCP wrapping pattern (see
ein_agent_worker/utcp/temporal_utcp.py): a factory returns a list of
``@function_tool`` callables, each with an explicit ``name_override``, a clear
docstring (the agent's only spec for the tool), a JSON-string return value, and
``{"error": ...}`` on failure instead of raising.

Unlike ein-agent there is no Temporal sandbox here, so the tools call the kapa
HTTP client directly inside the closure rather than dispatching an activity.
"""

import json
import logging
from collections.abc import Callable

from agents import function_tool

from kapa_agent.config import AppConfig
from kapa_agent.kapa_client import KapaClient

logger = logging.getLogger(__name__)

# How many retrieval chunks to surface to the agent at most.
_MAX_CHUNKS = 6
# Truncate each chunk so a single tool call cannot blow up the context window.
_MAX_CHUNK_CHARS = 1200


def _describe(payload: object) -> str:
    """A short, log-safe description of a response's top-level shape."""
    if isinstance(payload, dict):
        return f'dict(keys={sorted(payload)})'
    if isinstance(payload, list):
        first = payload[0] if payload else None
        inner = sorted(first) if isinstance(first, dict) else type(first).__name__
        return f'list(len={len(payload)}, item_keys={inner})'
    return type(payload).__name__


def _find_list(payload: object, keys: tuple[str, ...]) -> list:
    """Return the chunk/source list from a kapa response, shape-defensively.

    kapa's response shape varies across versions and endpoints: the payload may
    be the list itself, or a dict holding the list under one of ``keys`` (and
    occasionally nested one level deeper, e.g. ``{"data": {...}}``).
    """
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    # Sometimes the real body is nested under a wrapper key.
    for wrapper in ('data', 'result', 'response'):
        nested = payload.get(wrapper)
        if isinstance(nested, (dict, list)):
            found = _find_list(nested, keys)
            if found:
                return found
    return []


def _normalize_chunks(payload: object) -> list[dict]:
    """Extract a uniform list of {title, url, text} from a retrieval response.

    kapa's response shape can vary slightly across versions, so we look for the
    chunk list under a few likely keys and read fields defensively.
    """
    raw = _find_list(
        payload,
        ('relevant_sources', 'search_results', 'results', 'chunks', 'sources'),
    )
    chunks = []
    for item in raw[:_MAX_CHUNKS]:
        if not isinstance(item, dict):
            continue
        text = (
            item.get('content')
            or item.get('text')
            or item.get('chunk')
            or item.get('snippet')
            or ''
        )
        chunks.append(
            {
                'title': item.get('source_title') or item.get('title') or '',
                'url': item.get('source_url') or item.get('url') or '',
                'text': text[:_MAX_CHUNK_CHARS],
            }
        )
    return chunks


def _normalize_sources(payload: object) -> list[dict]:
    """Extract {title, url} citations from a chat response."""
    raw = _find_list(payload, ('relevant_sources', 'sources', 'results'))
    sources = []
    for item in raw:
        if isinstance(item, dict):
            sources.append(
                {
                    'title': item.get('source_title') or item.get('title') or '',
                    'url': item.get('source_url') or item.get('url') or '',
                }
            )
    return sources


def create_kapa_tools(client: KapaClient, config: AppConfig) -> list[Callable]:
    """Create the kapa.ai function tools for the agent.

    Args:
        client: An open KapaClient.
        config: App config (used for the user email passed to kapa chat).

    Returns:
        A list of ``@function_tool`` callables to attach to the agent.
    """

    @function_tool(name_override='search_kapa_knowledge')
    async def search_kapa_knowledge(query: str) -> str:
        """Semantic search over the kapa.ai knowledge base (no answer generation).

        Use this to pull relevant documentation passages as context, then reason
        over them yourself to compose the answer. Prefer this for most questions:
        it returns the raw source chunks so YOU stay in control of the wording.

        Args:
            query: A focused, self-contained search query describing what you
                need (e.g. "how to configure TLS for the ingress charm").

        Returns:
            JSON string: {"chunks": [{"title", "url", "text"}, ...]} or
            {"error": "..."}.
        """
        logger.info('search_kapa_knowledge: %s', query)
        try:
            payload = await client.retrieval(query)
            logger.debug('retrieval raw payload type=%s', _describe(payload))
            return json.dumps({'chunks': _normalize_chunks(payload)}, indent=2)
        except Exception as e:  # noqa: BLE001 - surface as tool error, don't crash the agent
            logger.error('search_kapa_knowledge failed: %s', e)
            return json.dumps({'error': str(e)})

    @function_tool(name_override='ask_kapa')
    async def ask_kapa(query: str) -> str:
        """Ask kapa.ai to generate a complete answer with citations (full RAG).

        Use this when the user wants a definitive, cited answer and you do not
        need to reshape it -- kapa runs its own LLM over its knowledge base and
        returns a finished answer plus the sources it used. Falls back well for
        broad "how do I..." questions.

        Args:
            query: The user's question, phrased as a complete question.

        Returns:
            JSON string: {"answer": str, "sources": [{"title", "url"}, ...]} or
            {"error": "..."}.
        """
        logger.info('ask_kapa: %s', query)
        try:
            payload = await client.chat(query, user_email=config.user_email)
            answer = payload.get('answer') or payload.get('response') or ''
            return json.dumps(
                {'answer': answer, 'sources': _normalize_sources(payload)},
                indent=2,
            )
        except Exception as e:  # noqa: BLE001
            logger.error('ask_kapa failed: %s', e)
            return json.dumps({'error': str(e)})

    return [search_kapa_knowledge, ask_kapa]
