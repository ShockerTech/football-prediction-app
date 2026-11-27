"""Pure helpers for the 'today and tomorrow' board (no I/O, no pydantic)."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo


def board_window(now_utc: datetime, tz: ZoneInfo) -> tuple[date, datetime, datetime]:
    """Local 'today', plus the UTC instants bounding local today 00:00 -> day-after-tomorrow 00:00.
    Built from local dates so DST changes don't produce a 23/25-hour mistake."""
    today = now_utc.astimezone(tz).date()
    start = datetime.combine(today, time.min, tzinfo=tz)
    end = datetime.combine(today + timedelta(days=2), time.min, tzinfo=tz)
    return today, start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def build_board(rows: list[dict[str, Any]], tz: ZoneInfo, today: date,
                generated_at: datetime) -> dict[str, Any]:
    days = {today: [], today + timedelta(days=1): []}
    for r in rows or []:
        local_day = datetime.fromisoformat(r["kickoff_at"]).astimezone(tz).date()
        if local_day in days:
            days[local_day].append({**r, "outcomes": r.get("outcomes") or []})
    for fixtures in days.values():
        fixtures.sort(key=lambda f: (f["kickoff_at"], f["id"]))
    return {
        "generated_at": generated_at.isoformat(),
        "timezone": tz.key,
        "days": [
            {"date": d.isoformat(), "label": "today" if i == 0 else "tomorrow", "fixtures": fx}
            for i, (d, fx) in enumerate(days.items())
        ],
    }
