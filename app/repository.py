from __future__ import annotations

from typing import Mapping, Sequence

import asyncpg

from app.domain import League, Match, MatchStatus, Odds1X2

UPSERT_SQL = """
insert into matches (
    provider, provider_match_id, league, season, kickoff_at, status,
    home_team, away_team, home_team_provider_id, away_team_provider_id,
    home_goals, away_goals,
    odds_home, odds_draw, odds_away, odds_bookmaker, odds_updated_at
) values ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17)
on conflict (provider, provider_match_id) do update set
    kickoff_at      = excluded.kickoff_at,
    status          = excluded.status,
    home_team       = excluded.home_team,
    away_team       = excluded.away_team,
    home_goals      = excluded.home_goals,
    away_goals      = excluded.away_goals,
    -- never overwrite stored odds with NULL (odds vanish from the API after kickoff)
    odds_home       = coalesce(excluded.odds_home,       matches.odds_home),
    odds_draw       = coalesce(excluded.odds_draw,       matches.odds_draw),
    odds_away       = coalesce(excluded.odds_away,       matches.odds_away),
    odds_bookmaker  = coalesce(excluded.odds_bookmaker,  matches.odds_bookmaker),
    odds_updated_at = coalesce(excluded.odds_updated_at, matches.odds_updated_at),
    updated_at      = now()
"""

APPLY_ODDS_SQL = """
update matches set
    odds_home = $3, odds_draw = $4, odds_away = $5,
    odds_bookmaker = $6, odds_updated_at = $7, updated_at = now()
where provider = $1 and provider_match_id = $2
"""


class MatchRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @property
    def pool(self) -> asyncpg.Pool:
        return self._pool

    @classmethod
    async def connect(cls, dsn: str) -> "MatchRepository":
        # statement_cache_size=0 keeps this compatible with Supabase's pgbouncer
        # (transaction-mode pooler on port 6543).
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=5, statement_cache_size=0)
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()

    # ------------------------------------------------------------------ writes

    async def upsert_matches(self, matches: Sequence[Match]) -> int:
        if not matches:
            return 0
        rows = []
        for m in matches:
            o = m.odds
            rows.append((
                m.provider, m.provider_match_id, m.league.value, m.season, m.kickoff_at,
                m.status.value, m.home_team, m.away_team,
                m.home_team_provider_id, m.away_team_provider_id,
                m.home_goals, m.away_goals,
                o.home if o else None, o.draw if o else None, o.away if o else None,
                o.bookmaker if o else None, o.updated_at if o else None,
            ))
        async with self._pool.acquire() as conn:
            await conn.executemany(UPSERT_SQL, rows)
        return len(rows)

    async def apply_odds(self, provider: str, odds: Mapping[str, Odds1X2]) -> int:
        if not odds:
            return 0
        rows = [
            (provider, mid, o.home, o.draw, o.away, o.bookmaker, o.updated_at)
            for mid, o in odds.items()
        ]
        async with self._pool.acquire() as conn:
            await conn.executemany(APPLY_ODDS_SQL, rows)
        return len(rows)

    # ---------------------------------------------------------------- progress

    async def is_done(self, provider: str, league: League, season: int, stage: str) -> bool:
        return await self._pool.fetchval(
            "select exists(select 1 from ingestion_progress "
            "where provider=$1 and league=$2 and season=$3 and stage=$4)",
            provider, league.value, season, stage,
        )

    async def mark_done(self, provider: str, league: League, season: int, stage: str) -> None:
        await self._pool.execute(
            "insert into ingestion_progress (provider, league, season, stage) "
            "values ($1,$2,$3,$4) "
            "on conflict (provider, league, season, stage) do update set completed_at = now()",
            provider, league.value, season, stage,
        )

    # ------------------------------------------------------------------- reads

    async def list_matches(
        self,
        *,
        league: League | None = None,
        season: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Match]:
        clauses: list[str] = []
        args: list = []
        if league:
            args.append(league.value)
            clauses.append(f"league = ${len(args)}")
        if season:
            args.append(season)
            clauses.append(f"season = ${len(args)}")
        args += [limit, offset]
        where = f"where {' and '.join(clauses)}" if clauses else ""
        sql = (
            f"select * from matches {where} order by kickoff_at desc "
            f"limit ${len(args) - 1} offset ${len(args)}"
        )
        return [_row_to_match(r) for r in await self._pool.fetch(sql, *args)]

    async def upcoming(self, days: int = 7) -> list[Match]:
        rows = await self._pool.fetch(
            "select * from matches where status = 'scheduled' and kickoff_at >= now() "
            "and kickoff_at < now() + make_interval(days => $1) order by kickoff_at",
            days,
        )
        return [_row_to_match(r) for r in rows]

    async def finished_matches(
        self,
        *,
        league: League | None = None,
        season: int | None = None,
    ) -> list[Match]:
        clauses: list[str] = [
            "home_goals is not null",
            "away_goals is not null",
        ]
        args: list = []
        if league:
            args.append(league.value)
            clauses.append(f"league = ${len(args)}")
        if season:
            args.append(season)
            clauses.append(f"season = ${len(args)}")
        where = " where " + " and ".join(clauses)
        sql = f"select * from matches{where} order by kickoff_at asc"
        rows = await self._pool.fetch(sql, *args)
        return [_row_to_match(r) for r in rows]


def _row_to_match(r: asyncpg.Record) -> Match:
    odds = None
    if r["odds_home"] is not None:
        odds = Odds1X2(
            home=r["odds_home"], draw=r["odds_draw"], away=r["odds_away"],
            bookmaker=r["odds_bookmaker"], updated_at=r["odds_updated_at"],
        )
    odds_open = None
    if r["odds_open_home"] is not None:
        odds_open = Odds1X2(
            home=r["odds_open_home"], draw=r["odds_open_draw"], away=r["odds_open_away"],
            bookmaker="Bet365 opening", updated_at=None,
        )
    return Match(
        provider=r["provider"], provider_match_id=r["provider_match_id"],
        league=League(r["league"]), season=r["season"], kickoff_at=r["kickoff_at"],
        status=MatchStatus(r["status"]), home_team=r["home_team"], away_team=r["away_team"],
        home_team_provider_id=r["home_team_provider_id"],
        away_team_provider_id=r["away_team_provider_id"],
        home_goals=r["home_goals"], away_goals=r["away_goals"], odds=odds,
        odds_open=odds_open,
    )