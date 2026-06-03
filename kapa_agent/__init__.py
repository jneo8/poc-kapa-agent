"""Local chatbot POC backed by kapa.ai.

An OpenAI Agents SDK agent (running on Gemini via LiteLLM, matching ein-agent's
model setup) that calls kapa.ai through `@function_tool`s. The agent does the
reasoning; kapa.ai is the knowledge source.
"""
