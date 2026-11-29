from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Local dev reads <repo>/.env; on Render the values come from real environment variables.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    database_url: str = ""
    embedding_api_key: str = ""
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = "openai/gpt-oss-20b"
    groq_fallback_model_2: str = "qwen/qwen3.8-27b"
    tavily_api_key: str = ""
    # Comma-separated list of browser origins allowed to call the API.
    cors_origins: str = "http://localhost:3000"


settings = Settings()




