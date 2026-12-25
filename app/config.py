from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://docqa:docqa@localhost:5432/docqa"
    api_key: str = Field(min_length=16)

    llm_base_url: str = "http://localhost:8080/v1"
    llm_api_key: str = ""
    llm_model: str = "local"
    embed_base_url: str = "http://localhost:8081/v1"
    embed_api_key: str = ""
    embed_model: str = "local"
    embed_dim: int = Field(default=768, ge=1, le=2000)  # HNSW index limit
    llm_timeout: float = 180.0

    max_upload_bytes: int = 5 * 1024 * 1024
    max_text_chars: int = 1_000_000
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0, le=100_000)
    top_k: int = Field(default=4, ge=1, le=20)

    worker_poll_seconds: float = 1.0
    job_max_attempts: int = 3
    job_stale_seconds: int = 600


@lru_cache
def get_settings() -> Settings:
    return Settings()
