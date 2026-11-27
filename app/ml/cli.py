"""
    python -m app.ml.cli train   [--splits 5] [--out models]
    python -m app.ml.cli predict [--days 7] [--sync] [--model models/xgb_1x2.joblib] [--csv preds.csv]
"""
import argparse
import asyncio
import json
import logging

from app.ml.features import matches_to_frame
from app.ml.predict import DEFAULT_MODEL, predict_upcoming
from app.ml.train import TrainConfig, train_model


async def amain(args: argparse.Namespace) -> None:
    from app.config import get_settings
    from app.repository import MatchRepository

    settings = get_settings()
    if args.command == "predict" and args.sync:
        from app.container import build_service  # needs the data-source API key
        async with build_service(settings) as service:
            print(json.dumps((await service.sync_upcoming(days=args.days)).__dict__, indent=2))

    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        if args.command == "train":
            history = matches_to_frame(await repo.finished_matches())
            summary = train_model(history, TrainConfig(n_splits=args.splits), out_dir=args.out)
            print(json.dumps({k: summary[k] for k in ("model_path", "report", "plot")}, indent=2))
            print(summary["calibration"]["verdict"])
            cv = summary["cv"]
            print(f"CV log loss {cv['logloss']:.4f} vs baseline {cv['baseline_logloss']:.4f}")
        else:
            df = await predict_upcoming(repo, args.model, args.days)
            print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            if args.csv:
                df.to_csv(args.csv, index=False)
    finally:
        await repo.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--splits", type=int, default=5)
    t.add_argument("--out", default="models")
    q = sub.add_parser("predict")
    q.add_argument("--days", type=int, default=7)
    q.add_argument("--sync", action="store_true", help="refresh upcoming fixtures from the provider first")
    q.add_argument("--model", default=DEFAULT_MODEL)
    q.add_argument("--csv")
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
