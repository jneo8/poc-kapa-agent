"""Configuration loaded from environment variables.

Follows ein-agent's convention of building config via Pydantic models whose
defaults come from ``os.getenv``. Load a local ``.env`` first (see __main__).
"""

import os

from pydantic import BaseModel, Field

# Default model family (gemini/gemini-3-flash-preview via LiteLLM).
DEFAULT_MODEL = 'gemini/gemini-3-flash-preview'
DEFAULT_KAPA_BASE_URL = 'https://api.kapa.ai'


class KapaConfig(BaseModel):
    """kapa.ai API connection settings.

    ``api_key`` and ``project_id`` are required to talk to kapa. ``integration_id``
    is optional but recommended so usage shows up under its own analytics bucket.
    """

    base_url: str = Field(
        default_factory=lambda: os.getenv('KAPA_BASE_URL', DEFAULT_KAPA_BASE_URL)
    )
    api_key: str = Field(default_factory=lambda: os.getenv('KAPA_API_KEY', ''))
    project_id: str = Field(default_factory=lambda: os.getenv('KAPA_PROJECT_ID', ''))
    integration_id: str = Field(default_factory=lambda: os.getenv('KAPA_INTEGRATION_ID', ''))

    def validate_required(self) -> None:
        """Raise a friendly error if mandatory credentials are missing."""
        missing = [
            name
            for name, value in (
                ('KAPA_API_KEY', self.api_key),
                ('KAPA_PROJECT_ID', self.project_id),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                'Missing required environment variables: '
                + ', '.join(missing)
                + '. Copy .env.example to .env and fill them in.'
            )


class AppConfig(BaseModel):
    """Top-level POC configuration."""

    kapa: KapaConfig = Field(default_factory=KapaConfig)
    # LiteLLM model string, e.g. "gemini/gemini-3-flash-preview". LiteLLM reads the
    # provider key (GEMINI_API_KEY) from the environment directly.
    model: str = Field(default_factory=lambda: os.getenv('EIN_AGENT_MODEL', DEFAULT_MODEL))
    # Optional email passed to kapa for per-user analytics/tracking.
    user_email: str = Field(default_factory=lambda: os.getenv('KAPA_USER_EMAIL', ''))
    # Hard cap on agent tool-calling turns per user message.
    agent_max_turns: int = Field(default_factory=lambda: int(os.getenv('AGENT_MAX_TURNS', '12')))

    @classmethod
    def from_env(cls) -> 'AppConfig':
        return cls()
