from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.board import board_window, build_board
from app.supabase_rest import build_headers


def _row(i, kickoff, outcomes="x"):
    return {"id": f"p:{i}", "kickoff_at": kickoff, "outcomes": None if outcomes is None else []}


def test_window_utc():
    now = datetime(2026, 11, 2, 15, 30, tzinfo=timezone.utc)
    today, start, end = board_window(now, ZoneInfo("UTC"))
    assert today.isoformat() == "2026-11-02"
    assert start.isoformat() == "2026-11-02T00:00:00+00:00"
    assert end.isoformat() == "2026-11-04T00:00:00+00:00"


def test_window_follows_user_timezone_and_dst():
    tz = ZoneInfo("America/New_York")  # DST ends 2026-11-01 -> that local day has 25 hours
    now = datetime(2026, 11, 1, 16, 0, tzinfo=timezone.utc)
    today, start, end = board_window(now, tz)
    assert today.isoformat() == "2026-11-01"
    assert start.isoformat() == "2026-11-01T04:00:00+00:00"     # midnight EDT
    assert end.isoformat() == "2026-11-03T05:00:00+00:00"       # midnight EST, 49h later
    # 02:30 UTC on Nov 2 is still the evening of Nov 1 in New York
    now2 = datetime(2026, 11, 2, 2, 30, tzinfo=timezone.utc)
    assert board_window(now2, tz)[0].isoformat() == "2026-11-01"


def test_grouping_by_local_day():
    tz = ZoneInfo("Africa/Accra")  # UTC+0
    now = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
    today, _, _ = board_window(now, tz)
    rows = [
        _row(1, "2026-11-03T19:00:00+00:00"),            # tomorrow
        _row(2, "2026-11-02T19:45:00+00:00", None),      # today, outcomes null -> []
        _row(3, "2026-11-02T12:30:00+00:00"),            # today, earlier
        _row(4, "2026-11-04T00:00:00+00:00"),            # day after tomorrow -> dropped
    ]
    b = build_board(rows, tz, today, now)
    assert [d["label"] for d in b["days"]] == ["today", "tomorrow"]
    assert [f["id"] for f in b["days"][0]["fixtures"]] == ["p:3", "p:2"]
    assert [f["id"] for f in b["days"][1]["fixtures"]] == ["p:1"]
    assert b["days"][0]["fixtures"][1]["outcomes"] == [] and b["timezone"] == "Africa/Accra"

    # the same instants viewed from Tokyo shift across the date line
    tokyo = ZoneInfo("Asia/Tokyo")
    today_t, _, _ = board_window(now, tokyo)
    assert today_t.isoformat() == "2026-11-02"
    b2 = build_board(rows, tokyo, today_t, now)
    assert [f["id"] for f in b2["days"][0]["fixtures"]] == ["p:3"]   # 21:30 JST on Nov 2
    assert [f["id"] for f in b2["days"][1]["fixtures"]] == ["p:2"]   # 04:45 JST on Nov 3


def test_supabase_key_headers():
    new = build_headers("sb_secret_abc")
    assert new["apikey"] == "sb_secret_abc" and "Authorization" not in new
    legacy = build_headers("eyJhbGciOi.payload.sig")
    assert legacy["Authorization"] == "Bearer eyJhbGciOi.payload.sig"
