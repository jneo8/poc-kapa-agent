"""Entry point: load env, build config, run the local chat loop.

Usage:
    uv run kapa-agent
    # or
    uv run python -m kapa_agent
"""

import logging
import sys

from dotenv import load_dotenv

from kapa_agent import chat
from kapa_agent.config import AppConfig


def main() -> None:
    # Load a local .env if present (does not override real env vars).
    load_dotenv()

    logging.basicConfig(
        level=logging.WARNING,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    # Bump our own package to INFO so tool calls are visible; keep deps quiet.
    logging.getLogger('kapa_agent').setLevel(logging.INFO)

    config = AppConfig.from_env()
    try:
        config.kapa.validate_required()
    except ValueError as e:
        print(f'Configuration error: {e}', file=sys.stderr)
        raise SystemExit(1) from e

    chat.main(config)


if __name__ == '__main__':
    main()
