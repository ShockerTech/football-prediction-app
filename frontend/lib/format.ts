import type { Fixture, OutcomeKey } from "./types";

export const OUTCOME_ORDER: OutcomeKey[] = ["home", "draw", "away"];

const LEAGUES: Record<string, string> = {
  premier_league: "Premier League",
  la_liga: "La Liga",
  bundesliga: "Bundesliga",
  serie_a: "Serie A",
  ligue_1: "Ligue 1",
};

export const leagueName = (key: string): string => LEAGUES[key] ?? key;
export const fmtPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
export const fmtOdds = (x: number): string => x.toFixed(2);
export const fmtEv = (x: number): string => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(1)}%`;

export const fmtTime = (iso: string): string =>
  new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

export const fmtDay = (ymd: string): string =>
  new Date(`${ymd}T12:00:00`).toLocaleDateString(undefined, {
    weekday: "long",
    day: "numeric",
    month: "short",
  });

export interface Row {
  key: OutcomeKey;
  label: string;
  model: number | null;
  odds: number | null;
  implied: number | null; // bookmaker probability with the margin removed
  ev: number | null;
  isValue: boolean;
}

/** One row per outcome. Uses the odds the model was evaluated against when a model run exists,
 *  otherwise the latest stored bookmaker odds (model columns stay empty). */
export function buildRows(f: Fixture): { rows: Row[]; margin: number | null } {
  const labels: Record<OutcomeKey, string> = { home: f.home_team, draw: "Draw", away: f.away_team };
  const byKey = new Map(f.outcomes.map((o) => [o.outcome, o] as const));
  const oddsOf = (k: OutcomeKey): number | null =>
    byKey.get(k)?.odds ?? (f.outcomes.length === 0 && f.odds ? f.odds[k] : null);

  const odds = OUTCOME_ORDER.map(oddsOf);
  const complete = odds.every((o): o is number => o !== null && o > 1);
  const overround = complete ? odds.reduce<number>((s, o) => s + 1 / (o as number), 0) : null;

  const rows = OUTCOME_ORDER.map((key, i) => {
    const o = byKey.get(key);
    const od = odds[i];
    return {
      key,
      label: labels[key],
      model: o ? o.model_prob : null,
      odds: od,
      implied: od !== null && overround ? 1 / od / overround : null,
      ev: o ? o.ev : null,
      isValue: o ? o.is_value : false,
    };
  });
  return { rows, margin: overround ? overround - 1 : null };
}
