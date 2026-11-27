# Football Prediction Pipeline

A sports prediction application that ingests historical football match data, trains a calibrated XGBoost model for 1X2 outcomes, and detects value bets by comparing model probabilities against bookmaker odds.

## Architecture Overview
- **Data Pipeline**: FastAPI + asyncpg. Fetches data via provider adapters (API-Football, 5DollarFootballAPI) into Supabase.
- **Machine Learning**: XGBoost 1X2 model with probability calibration (temperature scaling). Includes market implied probability features to reduce longshot bias.
- **Value Detection**: Flags outcomes where Expected Value (EV) > threshold, with optional LLM (Groq) analysis.
- **Backtest**: Validates model ROI against historical Bet365 closing odds.

## Requirements
- Python 3.12+
- PostgreSQL (via Supabase)
- Git

## Setup & Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/ShockerTech/football-prediction-app.git
   cd YOUR_REPO_NAME




Create and activate a virtual environment

powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
Install dependencies


pip install -r requirements.txt
Environment Variables
Copy the example file and fill in your keys:


copy .env.example .env

You will need to set:

SUPABASE_DB_URL (from Supabase dashboard)

API_FOOTBALL_KEY (or FIVEDOLLARFOOTBALL_API_KEY)

GROQ_API_KEY (for LLM analysis, optional)

How to Run
Run the backtest (verifies model ROI on historical data):


python scripts/backtest_value_bets.py
Run live value detection (requires fixtures in DB):


python -m app.value.cli run --no-analysis
Train the model (optional, if you have new data):


python -m app.ml.cli train --splits 5








# Football data pipeline

FastAPI + API-Football (free tier) -> Supabase Postgres.

## Setup
1. Run `sql/schema.sql` in the Supabase SQL editor.
2. `cp .env.example .env` and fill in `API_FOOTBALL_KEY`, `SUPABASE_DB_URL`, `ADMIN_TOKEN`.
3. `pip install -r requirements.txt`

## Run
    python -m app.cli backfill        # last 3 completed seasons, 5 leagues (resumable)
    python -m app.cli upcoming        # next 7 days of fixtures + odds
    uvicorn app.main:app              # API: /matches, /fixtures/upcoming, POST /ingest/*

Schedule `upcoming` daily (cron / Supabase scheduled job). It snapshots pre-match
odds, which is the only way to build an odds history on API-Football.

## Free-tier behaviour
- 100 requests/day, 10/minute: requests are spaced automatically; a daily-quota hit
  stops the run cleanly and the next run resumes (`ingestion_progress` table).
- Seasons outside your plan raise a plan error that is logged per league-season; the run continues.
- Roughly 15 requests for fixtures; odds pages (10 fixtures each) are the expensive part.

## Switching to Sportmonks
1. Create `app/providers/sportmonks.py` with a class implementing `FootballDataProvider`
   (league-id map, status mapping, parsing, auth: all provider-specific code lives there).
2. Register it in `app/providers/factory.py` (one line).
3. Set `FOOTBALL_PROVIDER=sportmonks`.
Rows are keyed by `(provider, provider_match_id)`, so both providers' data can coexist.
Team ids are provider-specific; cross-provider team matching would need a mapping table.
