"""Agent construction.

A single OpenAI Agents SDK ``Agent`` whose only capabilities are the kapa.ai
tools. Kept deliberately small -- this is a POC, not the ein-agent multi-agent
graph -- but it follows the same shape: name + model + instructions + tools.
"""

from collections.abc import Callable

from agents import Agent

INSTRUCTIONS = """\
You are a documentation assistant. You answer the user's questions ONLY using \
the kapa.ai knowledge base, which you reach through your tools.

Tools:
- `search_kapa_knowledge(query)`: semantic search that returns raw doc chunks. \
Prefer this. Read the chunks and write the answer yourself, in your own words.
- `ask_kapa(query)`: asks kapa to generate a full, cited answer. Use this for \
broad open-ended questions, or as a fallback when search chunks are thin.

Rules:
- Always ground your answer in tool results. Do NOT answer from prior knowledge. \
If you did not call a tool this turn, you are probably doing it wrong.
- If the tools return nothing relevant or an error, say so plainly rather than \
guessing.
- Cite the source URLs you used at the end of your answer under a "Sources:" \
heading. Never invent URLs.
- Keep answers concise and to the point.
"""


def build_agent(model: str, tools: list[Callable]) -> Agent:
    """Build the kapa-backed documentation agent.

    Args:
        model: LiteLLM model string (e.g. "gemini/gemini-2.5-flash").
        tools: The kapa.ai function tools.

    Returns:
        A configured Agent. Run it with a RunConfig whose model_provider is
        GeminiCompatibleLitellmProvider (see chat.py).
    """
    return Agent(
        name='KapaDocsAgent',
        model=model,
        instructions=INSTRUCTIONS,
        tools=tools,
    )
