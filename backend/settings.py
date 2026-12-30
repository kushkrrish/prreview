"""Environment-based application configuration."""

from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


EnvironmentName = Literal["development", "dev", "staging", "production", "prod"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and an optional .env file."""

    @property
    def EMBEDDING_DIMENSIONS(self) -> int:
        """Compatibility alias for the configured embedding width."""
        return self.OPENAI_EMBEDDING_DIMENSIONS

    ENVIRONMENT: EnvironmentName = Field(
        default="development",
        description="Deployment environment: development/dev, staging, or production/prod.",
    )
    DATABASE_URL: str = Field(
        description="Postgres connection URL, including SSL mode in production."
    )
    # --- Voyage AI Embeddings (Primary) ---
    VOYAGE_API_KEY: str | None = None
    VOYAGE_EMBEDDING_MODEL: str = "voyage-code-4"

    # Single source of truth for PostgreSQL Vector(N) & Voyage output_dimension
    # Valid values for voyage-code-4: 256, 512, 1024 (default), 2048
    EMBEDDING_DIMENSIONS: int = 1024
    VOYAGE_RPM_LIMIT: int = 3       # Matches your current Voyage dashboard limit (bump to 2000 after adding billing)
    VOYAGE_TPM_LIMIT: int = 10_000  # Matches your current 10,000 TPM limit
    VOYAGE_MAX_RETRIES: int = 6
    # --- Versioning strings for FileIngestion cache invalidation ---
    CHUNKER_VERSION: str = "ast-v1"
    EMBEDDING_CONFIG_VERSION: str = "dim-1024-v1"
    GEMINI_API_KEY: str = Field(
        description="Google Gemini API key for the primary embedding provider."
    )
    GROQ_API_KEY: str = Field(
        default="not-configured-yet",
        validation_alias=AliasChoices("GROQ_API_KEY", "GROQ_API_KEy"),
        description="Legacy Groq API key retained for compatibility.",
    )
    GROQ_REVIEW_MODEL: str = Field(
        default="openai/gpt-oss-20b",
        description="Groq model used for structured security findings.",
    )
    GROQ_MAX_INPUT_TOKENS: int = Field(
        default=7000,
        gt=0,
        description="Largest estimated prompt sent to Groq before Gemini is selected instead.",
    )
    OPENROUTER_API_KEY: str = Field(
        default="not-configured-yet",
        description="OpenRouter API key used for security reviews.",
    )
    OPENROUTER_REVIEW_MODEL: str = Field(
        default="openai/gpt-oss-20b",
        description="OpenRouter model used for structured security findings.",
    )
    OPENROUTER_TIMEOUT_SECONDS: float = Field(
        default=60.0,
        gt=0,
        description="Maximum wait for one OpenRouter review request.",
    )
    OPENAI_API_KEY: str = Field(
        default="not-configured-yet",
        validation_alias=AliasChoices("OPENAI_API_KEY", "OPEN_API_KEY"),
        description="OpenAI API key used for LLM and embedding calls.",
    )
    OPENAI_EMBEDDING_MODEL: str = Field(
        default="text-embedding-3-large",
        description="OpenAI embedding model used for code memory indexing.",
    )
    OPENAI_EMBEDDING_DIMENSIONS: int = Field(
        default=768,
        gt=0,
        description="Embedding dimensionality stored in pgvector. Must match Vector(N) in models.py.",
    )
    GITHUB_APP_ID: int = Field(
        default=0,
        ge=0,
        description="Numeric GitHub App ID used to mint installation access tokens.",
    )
    EVAL_GITHUB_INSTALLATION_ID: int | None = Field(
        default=None,
        gt=0,
        description="GitHub App installation id used by the offline evaluation runner.",
    )
    GITHUB_WEBHOOK_SECRET: str = Field(
        default="not-configured-yet",
        description="Shared secret used to verify GitHub webhook signatures.",
    )
    GITHUB_PRIVATE_KEY_PATH: str = Field(
        default="not-configured-yet",
        description="Filesystem path to the GitHub App private key PEM file.",
    )
    REDIS_URL: str = Field(
        default="redis://127.0.0.1:6379/0",
        description="Redis connection URL for ARQ background jobs.",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Python logging level for application logs.",
    )
    API_HOST: str = Field(
        default="0.0.0.0",
        description="Host interface where the FastAPI server binds.",
    )
    API_PORT: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="TCP port where the FastAPI server listens.",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )
    OPENROUTER_MAX_INPUT_TOKENS: int = 100_000  # adjust to whatever ceiling makes sense for your models
    MIN_CONFIDENCE_TO_POST: float = 0.6
    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Ensure the database URL targets a Postgres-compatible instance."""
        valid_prefixes = ("postgres://", "postgresql://", "postgresql+asyncpg://", "postgresql+psycopg://")
        if not value.startswith(valid_prefixes):
            raise ValueError(f"DATABASE_URL must start with one of {valid_prefixes}")
        return value

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate the configured logging level."""
        normalized = value.upper()
        allowed_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if normalized not in allowed_levels:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed_levels)}")
        return normalized


settings = Settings()
