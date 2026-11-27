from __future__ import annotations

from typing import Callable

from app.config import Settings
from app.providers.api_football import ApiFootballProvider
from app.providers.base import FootballDataProvider

# To add Sportmonks: write SportmonksProvider(FootballDataProvider), add one line here,
# set FOOTBALL_PROVIDER=sportmonks. Nothing else in the codebase changes.
_REGISTRY: dict[str, Callable[[Settings], FootballDataProvider]] = {
    ApiFootballProvider.name: lambda s: ApiFootballProvider(
        api_key=s.api_football_key,
        base_url=s.api_football_base_url,
        bookmaker_id=s.odds_bookmaker_id,
        requests_per_minute=s.requests_per_minute,
        quota_reserve=s.daily_quota_reserve,
    ),
}


def build_provider(settings: Settings) -> FootballDataProvider:
    try:
        return _REGISTRY[settings.football_provider](settings)
    except KeyError:
        raise ValueError(
            f"Unknown FOOTBALL_PROVIDER {settings.football_provider!r}; known: {sorted(_REGISTRY)}"
        ) from None
