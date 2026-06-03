"""Local interactive chat loop.

A plain async REPL -- no Temporal, no workflow, no polling. Each user message
runs one ``Runner.run`` turn (the agent may call kapa tools several times within
that turn, bounded by ``max_turns``). Conversation history is carried forward
with the SDK's ``to_input_list()`` so follow-up questions have context.
"""

import asyncio

# Importing readline transparently upgrades the builtin input() with line
# editing: arrow keys (cursor movement + up/down history), Home/End, Ctrl-A/E,
# etc. It is a no-op import we never call directly. Not available on some
# platforms (e.g. stock Windows), so fail soft.
try:
    import readline  # noqa: F401
except ImportError:  # pragma: no cover - platform without readline
    pass

from agents import RunConfig, Runner
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from kapa_agent.agent import build_agent
from kapa_agent.config import AppConfig
from kapa_agent.kapa_client import KapaClient
from kapa_agent.provider import GeminiCompatibleLitellmProvider
from kapa_agent.tools import create_kapa_tools

_EXIT_WORDS = {'exit', 'quit', ':q', 'bye'}


async def run_chat(config: AppConfig) -> None:
    """Run the interactive chat loop until the user exits."""
    console = Console()
    run_config = RunConfig(
        model_provider=GeminiCompatibleLitellmProvider(),
        tracing_disabled=True,
    )

    async with KapaClient(config.kapa) as client:
        tools = create_kapa_tools(client, config)
        agent = build_agent(config.model, tools)

        console.print(
            Panel.fit(
                f'[bold]kapa.ai docs agent[/bold]\n'
                f'model: [cyan]{config.model}[/cyan]   '
                f'project: [cyan]{config.kapa.project_id}[/cyan]\n'
                f'Ask a question. Type [yellow]exit[/yellow] to quit.',
                border_style='blue',
            )
        )

        # Running conversation history in the SDK's input-item format.
        history: list = []

        while True:
            try:
                # Print the styled prompt separately, then read with the
                # builtin input() so readline drives line editing without
                # miscounting the prompt's ANSI color codes.
                console.print('\n[bold green]you ›[/bold green] ', end='')
                user_input = input().strip()
            except (EOFError, KeyboardInterrupt):
                console.print('\n[dim]bye[/dim]')
                return

            if not user_input:
                continue
            if user_input.lower() in _EXIT_WORDS:
                console.print('[dim]bye[/dim]')
                return

            history.append({'role': 'user', 'content': user_input})

            with console.status('[dim]thinking…[/dim]', spinner='dots'):
                try:
                    result = await Runner.run(
                        agent,
                        input=history,
                        max_turns=config.agent_max_turns,
                        run_config=run_config,
                    )
                except Exception as e:  # noqa: BLE001 - keep the REPL alive on errors
                    console.print(f'[red]error:[/red] {e}')
                    # Drop the failed user turn so history stays consistent.
                    history.pop()
                    continue

            answer = result.final_output or '(no answer)'
            console.print('[bold blue]agent ›[/bold blue]')
            console.print(Markdown(answer))

            # Carry full history (tool calls included) forward for context.
            history = result.to_input_list()


def main(config: AppConfig) -> None:
    asyncio.run(run_chat(config))
