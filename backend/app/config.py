from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Local dev reads <repo>/.env; on Render the values come from real environment variables.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    database_url: str = ""


settings = Settings()
