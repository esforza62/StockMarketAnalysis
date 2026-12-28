"""Daily snapshot job: run the regime-conditioned backtest across a tracking
universe at multiple intervals, and append a structured record to a log file.

Meant to run on a schedule (see the repo's Routine / cron setup). Each run
appends one JSON object per interval to the log, so 30 days of daily runs
build up a time series that can be checked for consistency -- does the same
strategy keep winning each regime, or does the ranking drift? -- and later
feed a dashboard.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import data as data_module
from . import db as db_module
from . import jsonfmt
from .bar_store import BarStore
from .regime_backtest import collect_trades, summarize_by_regime

# 15m's rolling window is intentionally short relative to 1d/1h/1w's full
# 2019-anchored history: 15-minute bars run ~4x hourly's density, so
# matching hourly's depth would multiply trade count/DB size/rebuild time
# by roughly that much and risk the 6-hour GitHub Actions job timeout on
# a full rebuild. 2 years keeps it in the same ballpark hourly already
# handles comfortably -- see --rolling-intervals below for how this stays
# a rolling window even when --start-date anchors the other intervals.
INTERVAL_PERIODS = {"1d": "2y", "1h": "730d", "1w": "5y", "15m": "730d"}

# Share of the universe that must have bars for an interval to count. A good
# night has 414 or 415 of 415; below this the vendor is failing, not a ticker.
MIN_COVERAGE = 0.9


def _tell_workflow(name: str, value: str) -> None:
    """Set a step output when running in GitHub Actions; nothing elsewhere."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")


def run_snapshot(tickers: list[str], interval: str, conn=None, start_date: str | None = None, confirm_bars: int = 3) -> dict:
    period = INTERVAL_PERIODS[interval]
    trades, latest_regime = collect_trades(tickers, period=period, interval=interval, start_date=start_date, confirm_bars=confirm_bars)
    run_at = datetime.now(timezone.utc).isoformat()

    record = {
        "run_at": run_at,
        "interval": interval,
        "period": period if not start_date else None,
        "start_date": start_date,
        "ticker_count": len(tickers),
        "tickers_loaded": int(len(latest_regime)),
        "tickers_with_trades": int(trades["ticker"].nunique()) if not trades.empty else 0,
        "total_trades": int(len(trades)),
        "summary": [],
    }

    if not trades.empty:
        summary = summarize_by_regime(trades)
        record["summary"] = summary.round(4).to_dict(orient="records")

    if conn is not None:
        db_module.write_trades(conn, run_at, interval, trades)
        db_module.write_latest_regime(conn, run_at, interval, latest_regime)
        db_module.write_technicals(conn, run_at, interval, latest_regime)

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a daily regime-backtest snapshot and log the results.")
    parser.add_argument("--tickers-file", default="smc_regime/tracking_universe.txt", help="path to a newline-delimited ticker list")
    parser.add_argument("--intervals", default="1d,1h", help="comma-separated intervals to run, e.g. 1d,1h")
    parser.add_argument("--log-file", default="backtest_logs/regime_strategy_log.jsonl", help="JSONL file to append results to")
    parser.add_argument("--db-file", default=str(db_module.DEFAULT_DB_PATH), help="SQLite file to write trade-level rows to")
    parser.add_argument("--skip-metadata", action="store_true", help="skip refreshing ticker exchange/sector metadata")
    parser.add_argument("--skip-valuation", action="store_true", help="skip refreshing forward/trailing P/E and next earnings date")
    parser.add_argument("--skip-news", action="store_true", help="skip refreshing headline sentiment (needs TIINGO_API_KEY)")
    parser.add_argument("--skip-macro", action="store_true", help="skip refreshing the macro levels strip")
    parser.add_argument("--news-days", type=int, default=7, help="how many days of headlines the sentiment read covers")
    parser.add_argument("--start-date", default=None, help="fixed calendar anchor (e.g. 2019-01-01) instead of the default rolling lookback -- use for a full rebuild")
    parser.add_argument(
        "--rolling-intervals", default=None,
        help="comma-separated intervals that stay on their INTERVAL_PERIODS rolling window even when --start-date "
             "is set for the rest (e.g. 15m, to keep it on a short window while 1d/1h/1w do a full historical rebuild)",
    )
    parser.add_argument(
        "--confirm-bars", type=int, default=3,
        help="require the regime to hold for this many consecutive bars before a trade's entry is tagged with it "
             "(--confirm-bars 1 disables confirmation, using the raw per-bar regime)",
    )
    parser.add_argument("--bar-store", default=None, help="folder that keeps the price bars between runs, so only new ones are downloaded")
    parser.add_argument(
        "--min-coverage", type=float, default=MIN_COVERAGE,
        help="stop with an error when fewer than this share of the tickers have bars for an interval",
    )
    args = parser.parse_args()

    store = BarStore(args.bar_store) if args.bar_store else None
    data_module.use_store(store)

    rolling_intervals = {i.strip() for i in args.rolling_intervals.split(",") if i.strip()} if args.rolling_intervals else set()

    tickers = [line.strip() for line in Path(args.tickers_file).read_text().splitlines() if line.strip()]
    intervals = [i.strip() for i in args.intervals.split(",") if i.strip()]

    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    conn = db_module.connect(args.db_file)

    if args.start_date:
        db_module.clear_trades(conn)

    if not args.skip_metadata:
        from . import metadata
        rows = metadata.build_ticker_metadata(tickers)
        db_module.upsert_ticker_metadata(conn, rows, datetime.now(timezone.utc).isoformat())

    if not args.skip_valuation:
        from . import valuation as valuation_module
        results = valuation_module.fetch_valuation_batch(tickers)
        db_module.upsert_valuation(conn, results, datetime.now(timezone.utc).isoformat())
        print(f"valuation: {len(results)}/{len(tickers)} tickers")

    if not args.skip_macro:
        # Cheap next to everything else here -- eight requests against the
        # un-gated chart endpoint -- and deliberately last, so a macro
        # failure cannot cost the run its trades, valuation or news.
        from . import macro as macro_module
        levels = macro_module.fetch_levels()
        db_module.upsert_macro_levels(conn, levels, datetime.now(timezone.utc).isoformat())
        print(f"macro: {len(levels)}/{len(macro_module.LEVELS)} levels")
        calendar = macro_module.load_calendar()
        left = macro_module.days_left(calendar)
        if left <= macro_module.EXPIRY_WARNING_DAYS:
            # An annotation on the run's page, not only a log line: the log
            # line alone went unread from 2026-11-06 to 2026-12-28.
            state = "has expired" if left < 0 else f"runs out in {left} days"
            print(f"::warning title=Economic calendar::It {state} (covers through {calendar.get('covers_through')}). "
                  "Put next year's dates in smc_regime/macro_calendar_build.py and run it.")

    if not args.skip_news:
        # Never fatal: fetch_sentiment_batch swallows per-ticker failures and
        # returns what it got, so a bad key or a Tiingo outage costs the run
        # its news column and nothing else. Zero back is worth saying out
        # loud though -- that is the shape a missing TIINGO_API_KEY takes,
        # and it would otherwise pass as "quiet news week" forever.
        from . import news as news_module
        news_rows = news_module.fetch_sentiment_batch(tickers, days=args.news_days)
        db_module.upsert_news_sentiment(conn, news_rows, args.news_days, datetime.now(timezone.utc).isoformat())
        print(f"news: {len(news_rows)}/{len(tickers)} tickers")
        if not news_rows:
            print("news: nothing came back -- check TIINGO_API_KEY", file=sys.stderr)

    failed = None
    with log_path.open("a") as f:
        for interval in intervals:
            start_date = None if interval in rolling_intervals else args.start_date
            record = run_snapshot(tickers, interval, conn=conn, start_date=start_date, confirm_bars=args.confirm_bars)
            loaded = record["tickers_loaded"]
            if loaded < args.min_coverage * len(tickers):
                # Not logged, and nothing after it is tried: this record would
                # say "no trades" where the truth is "no data", and the next
                # interval asks the same vendor. The error exit is what keeps
                # the workflow from publishing this database over a good one,
                # which is exactly what happened on 2026-12-25.
                failed = f"{interval}: bars for only {loaded} of {len(tickers)} tickers"
                break
            if interval == "1d":
                _tell_workflow("daily_ok", "true")          # the grades need this interval alone
            # Sanitised for the same reason the dashboard payloads are: a
            # strategy whose every trade in a bucket is still open has no
            # realised mean, and json.dumps would write that as the bare
            # token NaN. Python reads it back, but it is not valid JSON and
            # anything else reading this log would choke on it.
            f.write(json.dumps(jsonfmt.finite(record)) + "\n")
            print(f"{interval}: {record['total_trades']} trades across {record['tickers_with_trades']}/{record['ticker_count']} tickers")

    conn.close()
    if store is not None:
        print(store.summary())
    if failed:
        print(f"::error title=Snapshot incomplete::{failed}. Nothing is published; the last good database stays.")
        sys.exit(1)


if __name__ == "__main__":
    main()
