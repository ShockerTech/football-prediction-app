# Deployment guide

```
GitHub Actions (cron) ──asyncpg──▶ Supabase Postgres ◀──HTTPS (PostgREST RPC)── FastAPI on Hugging Face Space
   sync fixtures/odds, value bets,                                                        ▲  X-API-Key
   Groq analyses                                                                          │
                                                          Browser ◀── Next.js on Vercel ──┘ (server-side proxy /api/board)
```

Why jobs are not on the Space: Hugging Face Spaces only allow outbound traffic on ports 80, 443 and 8080,
so a Space cannot reach Supabase Postgres on 5432/6543. The Space therefore reads through Supabase's
HTTPS REST API; everything that needs a direct Postgres connection runs in GitHub Actions.

## Environment variables

| Where | Name | Value / source |
|---|---|---|
| HF Space (secret) | `SUPABASE_URL` | Supabase > Project Settings > API > Project URL |
| HF Space (secret) | `SUPABASE_SECRET_KEY` | Supabase > Settings > API Keys > **Secret** key (`sb_secret_...`); legacy `service_role` JWT also works |
| HF Space (secret) | `READ_API_KEY` | any long random string (`openssl rand -hex 32`) |
| HF Space (variable) | `DISPLAY_TIMEZONE` | optional, default `UTC` |
| Vercel (server-side) | `BACKEND_URL` | `https://<hf-username>-<space-name>.hf.space` |
| Vercel (server-side) | `BACKEND_API_KEY` | same value as `READ_API_KEY` |
| Vercel (optional) | `DISPLAY_TIMEZONE` | fallback timezone |
| GitHub secret | `SUPABASE_DB_URL` | Supabase > Connect > **Session pooler** URI (runners are IPv4-only) |
| GitHub secret | `API_FOOTBALL_KEY` | dashboard.api-football.com |
| GitHub secret | `GROQ_API_KEY` | console.groq.com |
| GitHub variable | `API_URL` | the Space URL (used to ping `/health`) |
| Local `.env` (bootstrap) | `SUPABASE_DB_URL`, `API_FOOTBALL_KEY`, `GROQ_API_KEY` | same as above |

Never prefix any of these with `NEXT_PUBLIC_`; the browser must not see them.

## Steps

1. **Supabase.** Create a project. In the SQL editor run, in order: `sql/schema.sql`, `sql/value_bets.sql`, `sql/board.sql`.
2. **Bootstrap locally** (one time; needs Python 3.11). `cp .env.example .env`, fill the local variables, then:
   ```
   pip install -r requirements.txt
   python -m app.cli backfill            # resumable; re-run on following days if the API quota runs out
   python -m app.ml.cli train            # writes models/xgb_1x2.joblib and the calibration report
   python -m app.cli upcoming --days 7
   python -m app.value.cli run --days 2
   ```
3. **GitHub.** Push this repo (commit `models/xgb_1x2.joblib`). Add the secrets and the `API_URL` variable from the table.
   Run the `daily-pipeline` workflow once manually (Actions > Run workflow) to confirm it passes.
4. **Hugging Face Space.** Create a Space with SDK **Docker** (blank template), then:
   ```
   bash deploy/make_space_bundle.sh space_bundle
   git clone https://huggingface.co/spaces/<user>/<space> space_repo
   cp -r space_bundle/. space_repo/ && cd space_repo
   git add . && git commit -m "deploy API" && git push      # password = a HF access token with write scope
   ```
   Add the three secrets in Space > Settings > Variables and secrets, then restart. Check
   `https://<user>-<space>.hf.space/health`, then `curl -H "X-API-Key: $READ_API_KEY" "https://<user>-<space>.hf.space/fixtures/board?tz=UTC"`.
5. **Vercel.** Import the GitHub repo, set **Root Directory** to `frontend`, add `BACKEND_URL` and `BACKEND_API_KEY`, deploy.
   (CLI alternative: `cd frontend && npx vercel --prod`.)
6. **Verify.** Open the Vercel URL. Empty days mean the daily job hasn't run yet or no fixtures fall in the window.

Local development: `uvicorn app.web:app --port 7860` (needs `requirements-api.txt` and the Space variables in `.env`),
then `cd frontend && cp .env.example .env.local && npm install && npm run dev`.
Image test: `docker build -t board-api . && docker run --rm -p 7860:7860 --env-file .env board-api`.

## Free-tier gotchas

- **Supabase** pauses free projects after a week of inactivity; the twice-daily job keeps it active. 500 MB database cap.
- **Hugging Face** free Spaces can sleep when idle; the job pings `/health`, and the Vercel proxy times out after 25 s, so the first request after a long sleep may show a retry message.
- **GitHub** disables scheduled workflows after 60 days without repository activity (public repos); push a commit or re-enable.
- **API-Football** free: 100 requests/day, 10/minute. **Groq** free limits are per-minute and per-day; failed analyses can be finished with `python -m app.value.cli analyze --run-id <uuid>`.
- **sklearn/xgboost versions**: the joblib model is a pickle. The workflow installs `requirements.txt` fresh, so if loading fails after a library update, retrain locally with the same versions or pin them.
