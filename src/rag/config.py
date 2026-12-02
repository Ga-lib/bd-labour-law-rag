"""Central configuration.

Every tunable value lives here and is read from environment variables (or a
local .env file). Code never reads os.environ directly, so there is one place
to see what the system depends on, and secrets never get hard-coded.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (Groq free tier). SecretStr hides the key in logs and reprs.
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    # Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_path: Path = Path("qdrant_storage")
    collection_name: str = "bd_labour_law"
    top_k: int = Field(default=5, ge=1, le=50)

    # Data
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")

    def require_groq_key(self) -> str:
        """Return the API key or fail with a clear message (only called when the LLM is used)."""
        if self.groq_api_key is None or not self.groq_api_key.get_secret_value():
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add it.")
        return self.groq_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
