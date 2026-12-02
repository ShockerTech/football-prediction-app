"""Leakage-free pre-match features.

Every feature for a match is computed from results of matches that kicked off
*strictly before* it (rolling window + shift(1)). Upcoming fixtures use each team's
latest state from the finished history.

The 1X2 model consumes FEATURES (pts/gf/ga/venue_win_rate + diffs). The binary
markets (BTTS, Over/Under 2.5) consume the BINARY_FEATURES added at the bottom:
scoring and conceding rates, recent BTTS/over-2.5 rates, and expected-goals
proxies for each team. Those extra columns are computed for every row but are not
in FEATURES, so the 1X2 pipeline is unchanged.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

CLASSES = ["home_win", "draw", "away_win"]  # label 0 / 1 / 2

BASE = ["pts_5", "gf_5", "ga_5", "venue_win_rate"]
FEATURES = (
    [f"home_{c}" for c in BASE]
    + [f"away_{c}" for c in BASE]
    + ["pts_5_diff", "gf_5_diff", "ga_5_diff", "venue_win_rate_diff"]
)
# Rows without a full 5-match history for both teams are dropped from training.
REQUIRED = [f"{s}_{c}" for s in ("home", "away") for c in ("pts_5", "gf_5", "ga_5")]

# Binary-market features (BTTS / Over-Under 2.5). Not part of FEATURES: the 1X2
# model ignores them, so adding them here cannot change its behaviour.
BINARY_BASE = [
    "scored_rate_5",       # fraction of last 5 where the team scored >= 1
    "conceded_rate_5",     # fraction of last 5 where the team conceded >= 1
    "btts_rate_5",         # fraction of last 5 where both teams scored
    "goals_for_5",         # average goals scored in last 5
    "goals_against_5",     # average goals conceded in last 5
    "total_goals_5",       # average total goals in last 5
    "over25_rate_5",       # fraction of last 5 with > 2.5 total goals
]
# The _diff variants were pruned: their correlation with the BTTS / O/U label is
# below the noise band (~0.03) and some are negative for O/U. Keeping them only
# added noise for XGBoost to overfit to.
BINARY_FEATURES = (
    [f"home_{c}" for c in BINARY_BASE]
    + [f"away_{c}" for c in BINARY_BASE]
)

EXPECTED_GOALS = [
    "expected_home_5",
    "expected_away_5",
    "expected_total_5",
    "btts_expected_5",
]
BINARY_FEATURES = BINARY_FEATURES + EXPECTED_GOALS

DEFAULT_PARAMS = dict(window=5, venue_window=10, venue_min_periods=5)


def matches_to_frame(matches: Sequence[Any]) -> pd.DataFrame:
    """list[app.domain.Match] -> DataFrame. Unplayed matches get NaN goals."""
    cols = ["match_id", "kickoff_at", "league", "season", "home_id", "away_id",
            "home_team", "away_team", "home_goals", "away_goals"]
    rows = [
        {
            "match_id": f"{m.provider}:{m.provider_match_id}",
            "kickoff_at": m.kickoff_at,
            "league": m.league.value,
            "season": m.season,
            "home_id": f"{m.provider}:{m.home_team_provider_id or m.home_team}",
            "away_id": f"{m.provider}:{m.away_team_provider_id or m.away_team}",
            "home_team": m.home_team,
            "away_team": m.away_team,
            "home_goals": m.home_goals,
            "away_goals": m.away_goals,
        }
        for m in matches
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["kickoff_at"] = pd.to_datetime(df["kickoff_at"], utc=True)
    df[["home_goals", "away_goals"]] = df[["home_goals", "away_goals"]].astype(float)
    return df


def _rolling_state(
    long: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Per-team rolling state after each played match.

    long has columns: match_id, team, is_home, kickoff_at, gf, ga, played.
    Returns the same rows plus the rolling BINARY_BASE columns (NaN where the
    window is incomplete).
    """
    p = long[long["played"]].copy()
    p["scored"] = (p["gf"] >= 1).astype(float)
    p["conceded"] = (p["ga"] >= 1).astype(float)
    p["both_scored"] = ((p["gf"] >= 1) & (p["ga"] >= 1)).astype(float)
    p["total_goals"] = p["gf"] + p["ga"]
    p["over25"] = (p["total_goals"] > 2.5).astype(float)

    def roll(col: str) -> pd.Series:
        return p.groupby("team", sort=False)[col].transform(
            lambda s: s.rolling(window, min_periods=window).mean())

    p["scored_rate_5"] = roll("scored")
    p["conceded_rate_5"] = roll("conceded")
    p["btts_rate_5"] = roll("both_scored")
    p["over25_rate_5"] = roll("over25")

    def roll_sum(col: str) -> pd.Series:
        return p.groupby("team", sort=False)[col].transform(
            lambda s: s.rolling(window, min_periods=window).sum()) / window

    p["goals_for_5"] = roll_sum("gf")
    p["goals_against_5"] = roll_sum("ga")
    p["total_goals_5"] = roll_sum("total_goals")
    return p


def build_features(
    matches: pd.DataFrame,
    window: int = 5,
    venue_window: int = 10,
    venue_min_periods: int = 5,
) -> pd.DataFrame:
    """matches: finished matches plus (optionally) upcoming ones with NaN goals.

    Returns one row per match (sorted by kickoff) with FEATURES, `played`, and
    `result` (0 home win / 1 draw / 2 away win; NaN if unplayed), plus the
    BINARY_FEATURES columns for the BTTS and O/U models.
    """
    df = matches.sort_values(["kickoff_at", "match_id"]).reset_index(drop=True).copy()
    if not df["match_id"].is_unique:
        raise ValueError("match_id must be unique")
    df["played"] = df["home_goals"].notna() & df["away_goals"].notna()
    if not df["played"].any():
        raise ValueError("no finished matches to build features from")

    def side(prefix: str, other: str, is_home: bool) -> pd.DataFrame:
        return pd.DataFrame({
            "match_id": df["match_id"], "team": df[f"{prefix}_id"], "is_home": is_home,
            "kickoff_at": df["kickoff_at"], "gf": df[f"{prefix}_goals"],
            "ga": df[f"{other}_goals"], "played": df["played"],
        })

    long = pd.concat([side("home", "away", True), side("away", "home", False)], ignore_index=True)
    long = long.sort_values(["team", "kickoff_at", "match_id"]).reset_index(drop=True)
    long["points"] = np.where(long["gf"] > long["ga"], 3.0, np.where(long["gf"] == long["ga"], 1.0, 0.0))
    long["win"] = (long["gf"] > long["ga"]).astype(float)
    long.loc[~long["played"], ["points", "win"]] = np.nan

    # "State after this match": rolling stats over each team's played matches.
    p = long[long["played"]].copy()
    p["pts_5"] = p.groupby("team", sort=False)["points"].transform(
        lambda s: s.rolling(window, min_periods=window).sum())
    p["gf_5"] = p.groupby("team", sort=False)["gf"].transform(
        lambda s: s.rolling(window, min_periods=window).sum())
    p["ga_5"] = p.groupby("team", sort=False)["ga"].transform(
        lambda s: s.rolling(window, min_periods=window).sum())
    p["venue_win_rate"] = p.groupby(["team", "is_home"], sort=False)["win"].transform(
        lambda s: s.rolling(venue_window, min_periods=venue_min_periods).mean())

    # Binary-market rolling state, computed *on `p` itself* so alignment is
    # positional (p is one row per (match_id, team) side for played matches).
    p["scored"] = (p["gf"] >= 1).astype(float)
    p["conceded"] = (p["ga"] >= 1).astype(float)
    p["both_scored"] = ((p["gf"] >= 1) & (p["ga"] >= 1)).astype(float)
    p["total_goals"] = p["gf"] + p["ga"]
    p["over25"] = (p["total_goals"] > 2.5).astype(float)

    def _roll_mean(col: str) -> pd.Series:
        return p.groupby("team", sort=False)[col].transform(
            lambda s: s.rolling(window, min_periods=window).mean())

    def _roll_avg(col: str) -> pd.Series:
        return p.groupby("team", sort=False)[col].transform(
            lambda s: s.rolling(window, min_periods=window).sum()) / window

    p["scored_rate_5"] = _roll_mean("scored")
    p["conceded_rate_5"] = _roll_mean("conceded")
    p["btts_rate_5"] = _roll_mean("both_scored")
    p["over25_rate_5"] = _roll_mean("over25")
    p["goals_for_5"] = _roll_avg("gf")
    p["goals_against_5"] = _roll_avg("ga")
    p["total_goals_5"] = _roll_avg("total_goals")

    binary_cols = BINARY_BASE
    team_state = ["pts_5", "gf_5", "ga_5"]
    binary_state_cols = list(binary_cols)

    # Played rows: pre-match features = state after the team's previous match.
    pre_p = pd.concat(
        [
            p.groupby("team", sort=False)[team_state + binary_state_cols].shift(1),
            p.groupby(["team", "is_home"], sort=False)[["venue_win_rate"]].shift(1),
        ],
        axis=1,
    )
    pre_p.insert(0, "match_id", p["match_id"])
    pre_p.insert(1, "is_home", p["is_home"])

    # Unplayed rows: pre-match features = latest state in the finished history.
    u = long.loc[~long["played"], ["match_id", "team", "is_home"]]
    last_team = p.groupby("team")[team_state + binary_state_cols].last().reset_index()
    last_venue = p.groupby(["team", "is_home"])[["venue_win_rate"]].last().reset_index()
    pre_u = (
        u.merge(last_team, on="team", how="left")
        .merge(last_venue, on=["team", "is_home"], how="left")
        .drop(columns="team")
    )

    pre = pd.concat([pre_p, pre_u], ignore_index=True)

    def side_frame(is_home: bool, prefix: str) -> pd.DataFrame:
        s = pre[pre["is_home"] == is_home].drop(columns="is_home")
        return s.rename(columns={c: f"{prefix}_{c}" for c in s.columns if c != "match_id"})

    out = df.merge(side_frame(True, "home"), on="match_id", how="left").merge(
        side_frame(False, "away"), on="match_id", how="left")

    # League-season average goals per team per match (for expected-goals features).
    # Guard against zero (early-season rows with no played matches).
    lg_avg = (
        out.groupby(["league", "season"])["home_goals"].transform("mean")
        + out.groupby(["league", "season"])["away_goals"].transform("mean")
    ) / 2.0
    lg_avg = lg_avg.replace(0, np.nan)

    out["expected_home_5"] = out["home_goals_for_5"] * out["away_goals_against_5"] / lg_avg
    out["expected_away_5"] = out["away_goals_for_5"] * out["home_goals_against_5"] / lg_avg
    out["expected_total_5"] = out["expected_home_5"] + out["expected_away_5"]
    out["btts_expected_5"] = (
        (1.0 - np.exp(-out["expected_home_5"]))
        * (1.0 - np.exp(-out["expected_away_5"]))
    )

    for c in BASE:
        out[f"{c}_diff"] = out[f"home_{c}"] - out[f"away_{c}"]
    for c in BINARY_BASE:
        out[f"{c}_diff"] = out[f"home_{c}"] - out[f"away_{c}"]

    out["result"] = np.where(
        ~out["played"], np.nan,
        np.where(out["home_goals"] > out["away_goals"], 0.0,
                 np.where(out["home_goals"] == out["away_goals"], 1.0, 2.0)),
    )
    return out