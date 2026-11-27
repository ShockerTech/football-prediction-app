from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which provider class the factory builds. The only knob needed to switch sources.
    football_provider: str = "api_football"

    # API-Football
    api_football_key: str | None = None
    api_football_base_url: str = "https://v3.football.api-sports.io"
    odds_bookmaker_id: int = 8
    requests_per_minute: int = 10      # free tier cap
    daily_quota_reserve: int = 3       # stop this many requests before the daily cap

    # Supabase (direct Postgres connection string)
    supabase_db_url: str

    admin_token: str | None = None
    backfill_seasons: int = 3
    
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_requests_per_minute: int = 20
    value_ev_threshold: float = 0.05

    # 5DollarFootballAPI (read by scripts/ingest_fivedollar_fixtures.py)
    fivedollar_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("FIVEDOLLARFOOTBALL_API_KEY", "FIVEDOLLAR_API_KEY"),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()