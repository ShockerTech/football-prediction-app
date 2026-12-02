export type OutcomeKey = "home" | "draw" | "away";

export interface Outcome {
  outcome: OutcomeKey;
  model_prob: number;
  odds: number;
  fair_prob: number;
  edge: number;
  ev: number;
  is_value: boolean;
}

export interface Odds {
  home: number;
  draw: number;
  away: number;
  bookmaker: string | null;
  updated_at: string | null;
}

export interface Fixture {
  id: string;
  league: string;
  kickoff_at: string;
  status: string;
  home_team: string;
  away_team: string;
  home_goals: number | null;
  away_goals: number | null;
  odds: Odds | null;
  outcomes: Outcome[];
  analysis: string | null;
  evaluated_at: string | null;
}

export interface Day {
  date: string; // YYYY-MM-DD in the requested timezone
  label: "today" | "tomorrow";
  fixtures: Fixture[];
}

export interface BoardData {
  generated_at: string;
  timezone: string;
  days: Day[];
}
