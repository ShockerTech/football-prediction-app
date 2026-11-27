"""
    python -m app.value.cli run     [--days 7] [--model models/xgb_1x2.joblib] [--threshold 0.05] [--no-analysis]
    python -m app.value.cli analyze --run-id <uuid>      # write analyses that are still missing
    python -m app.value.cli show    [--run-id <uuid>] [--limit 20]
"""
import argparse
import asyncio
import json
import logging
from dataclasses import asdict
from uuid import UUID

from app.ml.predict import DEFAULT_MODEL


async def amain(args: argparse.Namespace) -> None:
    from app.config import get_settings
    from app.repository import MatchRepository
    from app.value.analysis import GroqAnalysisWriter
    from app.value.repository import ValueRepository
    from app.value.service import ValueBetService

    s = get_settings()
    repo = await MatchRepository.connect(s.supabase_db_url)
    values = ValueRepository(repo.pool)
    writer = None
    wants_writer = args.command == "analyze" or (args.command == "run" and not args.no_analysis)
    if wants_writer:
        writer = GroqAnalysisWriter(s.groq_api_key, s.groq_model, s.groq_base_url, s.groq_requests_per_minute)
    try:
        if args.command == "run":
            svc = ValueBetService(repo, values, writer, args.threshold or s.value_ev_threshold)
            print(json.dumps(asdict(await svc.run(args.model, args.days, generate_analysis=not args.no_analysis)), indent=2))
        elif args.command == "analyze":
            svc = ValueBetService(repo, values, writer)
            print(json.dumps(asdict(await svc.generate_analyses(UUID(args.run_id))), indent=2))
        else:
            for r in await values.show(UUID(args.run_id) if args.run_id else None, args.limit):
                print(f"{r['kickoff_at']:%Y-%m-%d %H:%M} {r['home_team']} vs {r['away_team']} | {r['outcome']:<4} "
                      f"model {float(r['model_prob']):.1%} odds {float(r['odds']):.2f} "
                      f"fair {float(r['fair_prob']):.1%} EV {float(r['ev']):+.1%}")
                if r["analysis"]:
                    print(f"    {r['analysis']}")
    finally:
        if writer:
            await writer.aclose()
        await repo.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--days", type=int, default=7)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--threshold", type=float)
    r.add_argument("--no-analysis", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--run-id", required=True)
    s = sub.add_parser("show")
    s.add_argument("--run-id")
    s.add_argument("--limit", type=int, default=20)
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
