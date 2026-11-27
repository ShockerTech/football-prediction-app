"""Leakage-free pre-match features.

Every feature for a match is computed from results of matches that kicked off
*strictly before* it (rolling window + shift(1)). Upcoming fixtures use each team's
latest state from the finished history.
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


def build_features(
    matches: pd.DataFrame,
    window: int = 5,
    venue_window: int = 10,
    venue_min_periods: int = 5,
) -> pd.DataFrame:
    """matches: finished matches plus (optionally) upcoming ones with NaN goals.

    Returns one row per match (sorted by kickoff) with FEATURES, `played`, and
    `result` (0 home win / 1 draw / 2 away win; NaN if unplayed).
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

    team_state = ["pts_5", "gf_5", "ga_5"]

    # Played rows: pre-match features = state after the team's previous match.
    pre_p = pd.concat(
        [
            p.groupby("team", sort=False)[team_state].shift(1),
            p.groupby(["team", "is_home"], sort=False)[["venue_win_rate"]].shift(1),
        ],
        axis=1,
    )
    pre_p.insert(0, "match_id", p["match_id"])
    pre_p.insert(1, "is_home", p["is_home"])

    # Unplayed rows: pre-match features = latest state in the finished history.
    u = long.loc[~long["played"], ["match_id", "team", "is_home"]]
    last_team = p.groupby("team")[team_state].last().reset_index()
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

    for c in BASE:
        out[f"{c}_diff"] = out[f"home_{c}"] - out[f"away_{c}"]
    out["result"] = np.where(
        ~out["played"], np.nan,
        np.where(out["home_goals"] > out["away_goals"], 0.0,
                 np.where(out["home_goals"] == out["away_goals"], 1.0, 2.0)),
    )
    return out
