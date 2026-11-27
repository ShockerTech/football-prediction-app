from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from app.ratelimit import RateLimiter

log = logging.getLogger(__name__)

MIN_WORDS, MAX_WORDS = 40, 60  # accepted range around the 50-word target

SYSTEM_PROMPT = (
    "You are a careful football analytics writer. You explain the output of a statistical model; "
    "you are not a tipster. Rules: use ONLY the numbers given in the user message. Never invent "
    "injuries, line-ups, news, head-to-head records or league positions. Write plain text in one "
    "paragraph: no markdown, no bullet points. Do not tell the reader to place a bet and do not "
    "promise outcomes. Make clear this is a model estimate that can be wrong."
)


class WriterQuotaExhausted(Exception):
    """The LLM provider's rate/daily limit is exhausted; resume later."""


@dataclass(frozen=True)
class FlaggedOutcome:
    outcome: str  # home | draw | away
    model_prob: float
    odds: float
    implied_prob: float
    fair_prob: float
    ev: float


@dataclass
class AnalysisContext:
    home_team: str
    away_team: str
    league: str
    kickoff_at: str
    form: dict[str, float | None]
    flagged: list[FlaggedOutcome]


class AnalysisWriter(ABC):
    name: ClassVar[str]
    model: str

    @abstractmethod
    async def write(self, ctx: AnalysisContext) -> str: ...

    async def aclose(self) -> None:
        return None


def word_count(text: str) -> int:
    return len(text.split())


def build_prompt(ctx: AnalysisContext) -> str:
    f = ctx.form

    def form_line(team: str, side: str, venue: str) -> str:
        pts = f.get(f"{side}_pts_5")
        if pts is None:
            return f"- {team}: not enough recent history"
        line = (f"- {team}: {pts:.0f} points from last 5 league matches, "
                f"{f[f'{side}_gf_5']:.0f} goals scored, {f[f'{side}_ga_5']:.0f} conceded")
        rate = f.get(f"{side}_venue_win_rate")
        if rate is not None:
            line += f"; won {rate * 100:.0f}% of last 10 {venue} games"
        return line

    labels = {"home": f"{ctx.home_team} win", "draw": "Draw", "away": f"{ctx.away_team} win"}
    outcome_lines = [
        f"- {labels[o.outcome]}: model probability {o.model_prob * 100:.1f}%, bookmaker odds {o.odds:.2f}, "
        f"implied probability {o.implied_prob * 100:.1f}% "
        f"(margin-adjusted {o.fair_prob * 100:.1f}%), expected value {o.ev * 100:+.1f}%"
        for o in ctx.flagged
    ]
    return "\n".join([
        f"Match: {ctx.home_team} vs {ctx.away_team} ({ctx.league}, {ctx.kickoff_at[:10]})",
        "Recent form (league matches only):",
        form_line(ctx.home_team, "home", "home"),
        form_line(ctx.away_team, "away", "away"),
        "Outcomes the model flags as potential value:",
        *outcome_lines,
        "",
        "Write about 50 words (between 45 and 55). For each flagged outcome give the model "
        "probability and the bookmaker's margin-adjusted implied probability, then explain why the "
        "model sees a gap using only the form data above (for example, recent form stronger than "
        "the price implies). If the form data does not explain the gap, say so instead of inventing a reason.",
    ])


class GroqAnalysisWriter(AnalysisWriter):
    name = "groq"

    def __init__(
        self,
        api_key: str | None,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        requests_per_minute: int = 20,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        import httpx

        self._httpx = httpx
        self._client = httpx.AsyncClient(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60.0)
        self.model = model
        self._limiter = RateLimiter(requests_per_minute)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def write(self, ctx: AnalysisContext) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(ctx)},
        ]
        text = await self._complete(messages)
        n = word_count(text)
        if not MIN_WORDS <= n <= MAX_WORDS:  # one corrective retry, keep whichever is closer to 50
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That was {n} words. Rewrite it in 45 to 55 words, "
                                            "same rules, plain text only."},
            ]
            retry = await self._complete(messages)
            if abs(word_count(retry) - 50) < abs(n - 50):
                text = retry
        if not MIN_WORDS <= word_count(text) <= MAX_WORDS:
            log.warning("analysis for %s vs %s has %d words", ctx.home_team, ctx.away_team, word_count(text))
        return text

    async def _complete(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "temperature": 0.3, "max_tokens": 160}
        for attempt in range(1, 4):
            await self._limiter.wait()
            try:
                resp = await self._client.post("/chat/completions", json=payload)
            except self._httpx.TransportError as exc:
                log.warning("groq transport error (attempt %d): %s", attempt, exc)
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code == 429:
                try:
                    wait = float(resp.headers.get("retry-after", 5 * attempt))
                except ValueError:
                    wait = 5.0 * attempt
                if wait > 120:  # a long wait means the daily quota is gone, not the per-minute cap
                    raise WriterQuotaExhausted(f"Groq asked to retry after {wait:.0f}s")
                await asyncio.sleep(wait)
                continue
            if resp.status_code >= 500:
                await asyncio.sleep(2**attempt)
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return " ".join(content.split()).strip('"')
        raise RuntimeError("Groq request failed after 3 attempts")
