from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence
from uuid import UUID

from app.value.analysis import FlaggedOutcome

INSERT_SQL = """
insert into value_bets (
    run_id, provider, provider_match_id, outcome, model_prob, odds, implied_prob, fair_prob,
    edge, ev, is_value, ev_threshold, odds_bookmaker, odds_updated_at, model_trained_at, context
) values ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16::jsonb)
"""

PENDING_SQL = """
select vb.provider, vb.provider_match_id, vb.outcome, vb.model_prob, vb.odds, vb.implied_prob,
       vb.fair_prob, vb.ev, vb.context
from value_bets vb
where vb.run_id = $1 and vb.is_value
  and not exists (
      select 1 from value_analyses va
      where va.run_id = vb.run_id and va.provider = vb.provider
        and va.provider_match_id = vb.provider_match_id)
order by vb.provider, vb.provider_match_id, vb.outcome
"""

SHOW_SQL = """
select vb.run_id, vb.outcome, vb.model_prob, vb.odds, vb.fair_prob, vb.ev, vb.evaluated_at,
       m.home_team, m.away_team, m.kickoff_at, va.analysis
from value_bets vb
join matches m on m.provider = vb.provider and m.provider_match_id = vb.provider_match_id
left join value_analyses va on va.run_id = vb.run_id and va.provider = vb.provider
     and va.provider_match_id = vb.provider_match_id
where vb.is_value and ($1::uuid is null or vb.run_id = $1)
order by vb.evaluated_at desc, vb.ev desc
limit $2
"""


@dataclass
class PendingMatch:
    provider: str
    provider_match_id: str
    context: dict[str, Any]
    flagged: list[FlaggedOutcome] = field(default_factory=list)


class ValueRepository:
    def __init__(self, pool) -> None:  # an asyncpg.Pool (shared with MatchRepository.pool)
        self._pool = pool

    async def save_evaluations(self, run_id: UUID, rows: Sequence[dict[str, Any]]) -> int:
        if not rows:
            return 0
        args = [
            (run_id, r["provider"], r["provider_match_id"], r["outcome"], r["model_prob"], r["odds"],
             r["implied_prob"], r["fair_prob"], r["edge"], r["ev"], r["is_value"], r["ev_threshold"],
             r["odds_bookmaker"], r["odds_updated_at"], r["model_trained_at"], json.dumps(r["context"]))
            for r in rows
        ]
        async with self._pool.acquire() as conn:
            await conn.executemany(INSERT_SQL, args)
        return len(args)

    async def pending_analyses(self, run_id: UUID) -> list[PendingMatch]:
        grouped: dict[tuple[str, str], PendingMatch] = {}
        for r in await self._pool.fetch(PENDING_SQL, run_id):
            key = (r["provider"], r["provider_match_id"])
            ctx = r["context"]
            if key not in grouped:
                grouped[key] = PendingMatch(*key, json.loads(ctx) if isinstance(ctx, str) else ctx)
            grouped[key].flagged.append(FlaggedOutcome(
                r["outcome"], float(r["model_prob"]), float(r["odds"]),
                float(r["implied_prob"]), float(r["fair_prob"]), float(r["ev"])))
        return list(grouped.values())

    async def save_analysis(self, run_id: UUID, provider: str, provider_match_id: str,
                            text: str, word_count: int, llm_model: str) -> None:
        await self._pool.execute(
            "insert into value_analyses (run_id, provider, provider_match_id, analysis, word_count, llm_model) "
            "values ($1,$2,$3,$4,$5,$6) on conflict (run_id, provider, provider_match_id) do nothing",
            run_id, provider, provider_match_id, text, word_count, llm_model)

    async def show(self, run_id: UUID | None = None, limit: int = 20):
        return await self._pool.fetch(SHOW_SQL, run_id, limit)
