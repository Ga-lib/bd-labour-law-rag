"""Central configuration.

Every tunable value lives here and is read from environment variables (or a
local .env file). Code never reads os.environ directly, so there is one place
to see what the system depends on, and secrets never get hard-coded.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (Groq free tier). SecretStr hides the key in logs and reprs.
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    # gpt-oss models reason before answering. "low" mixed up situations that have different
    # amounts in one long sentence of the Act (such as §19), so answers use "medium".
    groq_reasoning_effort: Literal["low", "medium", "high"] = "medium"
    # Evaluation judge: a different model from the generator (no self-grading), with its
    # own free-tier quota. Medium effort: claim-by-claim checking benefits from reasoning.
    judge_model: str = "openai/gpt-oss-20b"
    judge_reasoning_effort: Literal["low", "medium", "high"] = "medium"
    groq_tpm_limit: int = 7500  # stay under the free tier's 8K tokens/minute per model

    # Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    model_cache_dir: Path = Path(".cache/models")
    qdrant_path: Path = Path("qdrant_storage")
    collection_name: str = "bd_labour_law"
    chunk_strategy: Literal["structure", "fixed"] = "structure"
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=200)  # per retriever, before fusion/rerank
    rrf_k: int = Field(default=60, ge=1)

    # Set by Render; the public host name the /mcp endpoint accepts.
    render_external_hostname: str | None = None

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
