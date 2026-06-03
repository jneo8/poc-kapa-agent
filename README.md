# kapa-agent — a tiny local chatbot backed by kapa.ai

A minimal proof-of-concept: a single [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/)
agent that answers questions using your [kapa.ai](https://docs.kapa.ai/api/overview)
knowledge base. It runs as a local CLI REPL.

## How it works

The agent does the reasoning; **kapa.ai is the data source**, reached through two tools:

- `search_kapa_knowledge(query)` → kapa **Retrieval**: semantic search, returns raw doc chunks for the agent to reason over.
- `ask_kapa(query)` → kapa **Chat**: full RAG, kapa returns a finished, cited answer.

Each turn:

1. You type a question into the REPL.
2. The agent (running on Gemini via LiteLLM) decides which kapa tool to call —
   it prefers `search_kapa_knowledge` and writes the answer itself, falling back
   to `ask_kapa` for broad questions.
3. The tool calls kapa.ai over HTTP and returns the results to the agent.
4. The agent grounds its answer in those results and cites the source URLs. It's
   instructed never to answer from prior knowledge — if the tools find nothing,
   it says so.

## Setup

```bash
cd poc-kapa-with-agent
cp .env.example .env   # then fill in KAPA_API_KEY, KAPA_PROJECT_ID, GEMINI_API_KEY
uv sync
```

You need:
- A **kapa API key** and **project ID** — from the kapa platform.
- A **Gemini API key** (`GEMINI_API_KEY`) — from https://aistudio.google.com/apikey.
  To use a different model, set `EIN_AGENT_MODEL` to any LiteLLM model string
  (and provide that provider's key).

## Run

```bash
source .env && uv run kapa-agent
```

Then chat:

```
you › how do I configure TLS?
agent › ...grounded answer with Sources: ...
you › exit
```
