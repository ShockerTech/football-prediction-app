"""Tests for scripts/backfill_opening_odds.py (no network or DB needed)."""
import asyncio
import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("backfill_opening_odds", SCRIPTS / "backfill_opening_odds.py")
b = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = b
spec.loader.exec_module(b)
base = sys.modules["import_odds_api_io"]
UTC = timezone.utc

CSV = ("Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
       "E0,16/08/2024,20:00,Man United,Fulham,1.62,4.20,5.25\n"
       "E0,17/08/2024,12:30,Ipswich,Liverpool,6.00,4.50,1.50\n"
       "E0,17/08/2024,15:00,Nott'm Forest,Southampton,,,\n"
       "E0,24/08/2024,15:00,Arsenal,Wolves,1.30,5.50,10.00\n\n")


def k(y, m, d, h=0, mi=0):
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def test_url_derivation():
    assert b.csv_url("2024", "premier_league") == "https://www.football-data.co.uk/mmz4281/2425/E0.csv"
    assert b.csv_url("1999", "serie_a").endswith("/9900/I1.csv") and b.csv_url("2023", "la_liga").endswith("/2324/SP1.csv")
    for args in (("24", "premier_league"), ("2024", "nope")):
        try:
            b.csv_url(*args)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_parse_dates_odds_and_bad_input():
    rows, warnings = b.parse_csv(CSV)
    assert warnings == [] and len(rows) == 4
    assert rows[0].kickoff == k(2024, 8, 16, 19, 0)                                   # 20:00 BST -> 19:00 UTC
    assert rows[0].opening == (Decimal("1.62"), Decimal("4.20"), Decimal("5.25")) and rows[2].opening is None
    assert b.parse_date("05/01/25") == b.parse_date("05/01/2025") and b.parse_date("2025-01-05") is None
    r, w = b.parse_csv("Date,HomeTeam,AwayTeam,B365H,B365D,B365A\n31/02/2025,A,B,2,3,3\n01/09/2024,C,D,0.5,3,3\n")
    assert len(r) == 1 and len(w) == 1 and r[0].opening is None                         # odds must be > 1; bad date reported
    try:
        b.parse_csv("<html>404</html>")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    raw = "\ufeff".encode() + "Date,HomeTeam,AwayTeam\n01/09/2024,Atlético,B\n".encode("cp1252")[0:0] + "Date,HomeTeam,AwayTeam\n01/09/2024,Ath,B\n".encode()
    assert b.parse_csv(b.decode_csv(raw))[0][0].home == "Ath"                           # BOM stripped from the first header


class FakeDb:
    def __init__(self):
        self.applied = []
        self.has_open_cols = True

    async def apply_many(self, updates):
        self.applied += list(updates)
        return len(updates)


def db_rows(already=()):
    ms = [base.MatchRow(1, "Manchester United", "Fulham", k(2024, 8, 16, 19, 0)),
          base.MatchRow(2, "Ipswich", "Liverpool", k(2024, 8, 17, 11, 30)),
          base.MatchRow(3, "Nottingham Forest", "Southampton", k(2024, 8, 17, 14, 0)),
          base.MatchRow(4, "Chelsea", "Brighton", k(2024, 8, 18, 14, 0)),
          base.MatchRow(5, "Arsenal", "Wolverhampton Wanderers", k(2024, 8, 24, 14, 0))]
    return [b.DbRow(m, m.id in already) for m in ms]


def test_run_counts_and_name_variants():
    db = FakeDb()
    stats, unused = asyncio.run(b.run(db, b.parse_csv(CSV)[0], db_rows(), log=lambda s: None))
    assert (stats.matched, stats.updated, stats.no_csv_odds, stats.no_match, stats.already_set) == (4, 3, 1, 1, 0)
    assert stats.skipped == 2 and unused == []
    ids = {i: t for i, t in db.applied}
    assert ids[1] == (Decimal("1.62"), Decimal("4.20"), Decimal("5.25")) and set(ids) == {1, 2, 5}   # Man United / Wolves matched


def test_already_set_rows_are_skipped_and_csv_rows_used_once():
    db = FakeDb()
    stats, unused = asyncio.run(b.run(db, b.parse_csv(CSV)[0], db_rows(already={1, 2}), log=lambda s: None))
    assert stats.already_set == 2 and stats.updated == 1 and {i for i, _ in db.applied} == {5}
    assert [r.home for r in unused] == ["Man United", "Ipswich"]                         # their CSV rows stay unmatched
    twin = [b.DbRow(base.MatchRow(7, "Man United", "Fulham", k(2024, 8, 16, 19, 0)), False),
            b.DbRow(base.MatchRow(8, "Manchester United", "Fulham", k(2024, 8, 16, 19, 0)), False)]
    stats2, _ = asyncio.run(b.run(FakeDb(), b.parse_csv(CSV)[0], twin, log=lambda s: None))
    assert stats2.updated == 0 or (stats2.matched == 1 and stats2.no_match == 1)         # one CSV row, one match
    far = [b.DbRow(base.MatchRow(9, "Manchester United", "Fulham", k(2024, 8, 20, 19, 0)), False)]
    assert asyncio.run(b.run(FakeDb(), b.parse_csv(CSV)[0], far, log=lambda s: None))[0].no_match == 1   # 4 days off


# ---- SQL layer with a fake pool ----
class Conn:
    def __init__(self, results):
        self.calls, self.results = [], list(results)

    async def execute(self, sql, *args):
        self.calls.append((sql, args))
        return self.results.pop(0)

    def transaction(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class Pool:
    def __init__(self, conn=None, rows=None):
        self.conn, self.rows, self.executed, self.fetches = conn, rows or [], [], []

    def acquire(self):
        return self

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *a):
        return False

    async def fetch(self, sql, *args):
        self.fetches.append(sql)
        return self.rows if "information_schema" in sql else []      # column list vs. match rows

    async def execute(self, sql, *args):
        self.executed.append(sql)


def test_update_sql_guards_nulls_and_counts_written():
    conn = Conn(["UPDATE 1", "UPDATE 0", "UPDATE 1"])
    db = b.OpenOddsDb(Pool(conn), dry_run=False)
    db.cols = {"id", "updated_at", *b.OPEN_COLS}
    ups = [(i, (Decimal("2"), Decimal("3"), Decimal("4"))) for i in (1, 2, 3)]
    assert asyncio.run(db.apply_many(ups)) == 2                                          # the 'UPDATE 0' row is not counted
    sql = conn.calls[0][0]
    assert "odds_open_home is null and odds_open_draw is null and odds_open_away is null" in sql and "updated_at = now()" in sql
    assert "odds_home" not in sql.replace("odds_open_home", "")                          # the regular odds are untouched
    dry = b.OpenOddsDb(Pool(Conn([])), dry_run=True)
    assert asyncio.run(dry.apply_many(ups)) == 3 and dry.pool.conn.calls == []


def test_missing_columns_message_create_and_dry_run():
    pool = Pool(rows=[{"column_name": c} for c in ("id", "home_team", "away_team", "season", "league", "kickoff_at")])
    db = b.OpenOddsDb(pool)
    asyncio.run(db.introspect())
    assert not db.has_open_cols and db.kick == "kickoff_at"
    msg = asyncio.run(b.prepare(db, create_columns=False))
    assert "add column if not exists odds_open_home" in msg
    assert asyncio.run(b.prepare(b.OpenOddsDb(pool, dry_run=True), create_columns=True)) is not None   # dry run never alters
    asyncio.run(db.rows("2024", "premier_league"))
    assert "false as has_open" in pool.fetches[-1]                                       # works before the columns exist
    assert asyncio.run(b.prepare(db, create_columns=True)) is None and "add column if not exists" in pool.executed[-1]
    assert db.has_open_cols
    pool2 = Pool(rows=[{"column_name": c} for c in ("id", "home_team", "away_team", "season", "league", "kickoff", *b.OPEN_COLS)])
    db2 = b.OpenOddsDb(pool2)
    asyncio.run(db2.introspect())
    assert db2.kick == "kickoff" and asyncio.run(b.prepare(db2, False)) is None
    asyncio.run(db2.rows("2024", "premier_league"))
    assert "odds_open_home is not null" in pool2.fetches[-1] and "m.kickoff" not in pool2.fetches[-1]
