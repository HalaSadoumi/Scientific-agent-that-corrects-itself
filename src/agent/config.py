from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROQ_BASE = "https://api.groq.com/openai/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    app_env: str = "dev"

    postgres_user: str = "agent"
    postgres_password: str = "change_me_postgres"
    postgres_db: str = "agent"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    storage_backend: Literal["sqlite", "postgres"] = "sqlite"

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str | None = None

    s3_access_key: str = "GK00000000000000000000000000000000"
    s3_secret_key: str = "dev-only-change-this-secret-before-sharing"
    s3_endpoint: str = "127.0.0.1:3900"
    s3_bucket: str = "uploads"
    s3_region: str = "garage"
    object_storage_backend: Literal["local", "s3"] = "local"

    data_dir: str = "data"
    max_upload_bytes: int = 20 * 1024 * 1024
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 180
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    # Optional explicit path is useful on Windows when Tesseract is installed
    # but its folder has not yet been added to the system PATH.
    tesseract_cmd: str | None = None

    # Optional OpenAI-compatible embeddings endpoint. No text leaves the machine
    # unless an endpoint and API key are explicitly configured.
    embedding_api_base: str | None = None
    embedding_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_backend: Literal["auto", "none", "api", "local"] = "auto"
    local_embedding_model: str = "NeuML/astrobert-small-embeddings"
    local_embedding_threads: int = Field(default=4, ge=1)
    local_embedding_batch_size: int = Field(default=8, ge=1)
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)

    neo4j_uri: str | None = None
    # Aura's downloaded credentials file calls this NEO4J_USERNAME; accept both names.
    neo4j_user: str | None = Field(
        default=None, validation_alias=AliasChoices("neo4j_user", "neo4j_username")
    )
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"

    # External evidence tiers (chosen per question): T1 scholarly (arXiv + OpenAlex),
    # T2 reference (Wikipedia) and T3 general web (self-hosted SearXNG + page fetch).
    searxng_url: str = "http://127.0.0.1:8888"
    openalex_api_key: str | None = None
    wikipedia_language: str = "en"
    web_fetch_pages: int = Field(default=3, ge=0, le=8)
    external_cache_seconds: int = Field(default=3600, ge=0)

    # Automation (n8n): when set, /articles endpoints require this in X-API-Key.
    automation_api_key: str | None = None

    llm_api_base: str | None = None
    llm_api_key: str | None = Field(default=None, repr=False)
    groq_api_key: str | None = Field(default=None, repr=False)
    gemini_api_key: str | None = Field(default=None, repr=False)
    llm_model: str | None = None
    llm_model_fallbacks: str | None = None
    verification_model: str | None = None
    verification_model_fallbacks: str | None = None
    # Claims checked per verifier call. Fewer calls save daily requests; smaller
    # batches stay under per-minute token limits (Groq free tier: 8K tokens/minute).
    verify_batch_size: int = Field(default=4, ge=1, le=20)

    # MLOps: Prometheus metrics and optional MLflow experiment tracking.
    metrics_enabled: bool = True
    worker_metrics_port: int = 19101
    mlflow_tracking_uri: str | None = None
    mlflow_experiment: str = "scientific-verification-agent"
    mlflow_log_answers: bool = False

    @field_validator("data_dir")
    @classmethod
    def resolve_data_dir(cls, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return str(path.resolve())

    @property
    def database_url(self) -> str:
        user = quote(self.postgres_user, safe="")
        password = quote(self.postgres_password, safe="")
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        auth = f":{quote(self.redis_password, safe='')}@" if self.redis_password else ""
        host = "127.0.0.1" if self.redis_host == "localhost" else self.redis_host
        return f"redis://{auth}{host}:{self.redis_port}/0"


@lru_cache
def get_settings() -> Settings:
    return Settings()
