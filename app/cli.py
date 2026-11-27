"""Long backfills are better run from the CLI than via HTTP:
    python -m app.cli backfill [--league premier_league ...] [--season 2023 ...] [--no-odds] [--force]
    python -m app.cli upcoming [--days 7]
"""
import argparse
import asyncio
import json
import logging
from dataclasses import asdict

from app.config import get_settings
from app.container import build_service
from app.domain import League


async def run(args: argparse.Namespace) -> None:
    async with build_service(get_settings()) as service:
        if args.command == "backfill":
            report = await service.backfill(
                [League(x) for x in args.league] if args.league else None,
                args.season or None,
                with_odds=not args.no_odds,
                force=args.force,
            )
        else:
            report = await service.sync_upcoming(days=args.days)
    print(json.dumps(asdict(report), indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--league", action="append", choices=[l.value for l in League])
    b.add_argument("--season", action="append", type=int)
    b.add_argument("--no-odds", action="store_true")
    b.add_argument("--force", action="store_true")
    u = sub.add_parser("upcoming")
    u.add_argument("--days", type=int, default=7)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
