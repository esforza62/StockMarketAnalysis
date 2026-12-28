"""smc_regime.bar_store: the nightly downloads a week of bars, and still sees exactly what a full download shows.

A fake Tiingo stands in for the vendor. It knows today's date, adjusts daily
prices for dividends the way the real one does (every earlier bar changes),
counts the rows it sends, and can refuse like the real one does when the
monthly allowance is used up. The property under test is always the same:
the stored route returns the frame the plain download returns, bar for bar.
"""
import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from smc_regime import bar_store, daily_snapshot, data
from smc_regime.regime_backtest import _why

KEY = "sekrit-token-123"
os.environ["TIINGO_API_KEY"] = KEY
ANCHOR = "2024-01-02"


class FakeTiingo:
    def __init__(self, tickers, first="2024-01-02", last="2026-12-31"):
        days = pd.bdate_range(first, last, tz="UTC")
        self.raw, self.dividends, self.rows, self.requests, self.refuse = {}, {}, 0, 0, None
        self.now, self.partial, self.extra = pd.Timestamp("2026-06-01 21:00", tz="UTC"), False, {}
        for n, t in enumerate(tickers):
            rng = np.random.default_rng(n)
            for interval, slots in (("1d", [pd.Timedelta(0)]),
                                    ("1hour", [pd.Timedelta(hours=14 + h) for h in range(7)]),
                                    ("15min", [pd.Timedelta(hours=14, minutes=30 + 15 * q) for q in range(26)])):
                index = pd.DatetimeIndex([d + s for d in days for s in slots])
                close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012 / np.sqrt(len(slots)), len(index))))
                open_ = close * (1 + rng.normal(0, 0.002, len(index)))
                self.raw[t, interval] = pd.DataFrame({
                    "open": open_, "high": np.maximum(open_, close) * 1.003, "low": np.minimum(open_, close) * 0.997,
                    "close": close, "volume": rng.integers(1_000, 9_000, len(index))}, index=index)

    def get(self, url, params=None, timeout=None, **kw):
        self.requests += 1
        r = requests.Response()
        r.url, r.status_code = f"{url}?token={params['token']}", 200
        if self.refuse:
            r.status_code, r._content = 429, self.refuse.encode()
            r.reason = "Too Many Requests"
            return r
        ticker = url.split("/")[-2]
        interval = params.get("resampleFreq", "1d")
        df = self.raw[ticker, interval]
        until = min(pd.Timestamp(params["endDate"], tz="UTC") + pd.Timedelta(days=1), self.now)
        df = df[(df.index >= pd.Timestamp(params["startDate"], tz="UTC")) & (df.index < until)]
        rows = []
        for when, bar in df.iterrows():
            bar = {k: float(v) for k, v in bar.items()}
            bar["close"] += self.extra.get((ticker, interval, when), 0.0)
            row = {"date": when.strftime("%Y-%m-%dT%H:%M:%S.000Z"), **bar}
            if interval == "1d":
                factor = 1.0
                for ex, f in self.dividends.get(ticker, ()):
                    if when < ex <= self.now:
                        factor *= f
                row.update({f"adj{k.title()}": v * factor for k, v in bar.items() if k != "volume"}, adjVolume=int(bar["volume"]))
            rows.append(row)
        self.rows += len(rows)
        r._content = json.dumps(rows).encode()
        return r


@contextlib.contextmanager
def vendor(fake):
    real_get, real_now = data.requests.get, pd.Timestamp.now
    data.requests.get = fake.get
    data.pd = type("P", (), {**{k: getattr(pd, k) for k in dir(pd) if not k.startswith("__")}})
    data.pd.Timestamp = type("T", (), {"now": staticmethod(lambda tz=None: fake.now), "__new__": lambda c, *a, **k: pd.Timestamp(*a, **k)})
    try:
        yield fake
    finally:
        data.requests.get, data.pd = real_get, pd
        data.use_store(None)


def fetch(store, ticker, interval, **kw):
    data.use_store(store)
    try:
        return data.fetch_ohlcv(ticker, interval=interval, **kw)
    finally:
        data.use_store(None)


def same(a, b):
    pd.testing.assert_frame_equal(a, b, check_freq=False, check_exact=True)


# --- three weeks of nights: always the plain download's frame, for a fraction of the rows ---------------------------
fake = FakeTiingo(["AAA", "BBB"])
fake.dividends["AAA"] = [(pd.Timestamp("2026-06-10", tz="UTC"), 0.9995)]          # a 0.05% dividend: small, and it must be caught
ASKS = [("1d", dict(start_date=ANCHOR)), ("1h", dict(start_date=ANCHOR)), ("15m", dict(period="730d"))]
with tempfile.TemporaryDirectory() as tmp, vendor(fake):
    bar_store.REFRESH_DAYS, kept = 10 ** 9, bar_store.REFRESH_DAYS                # the periodic refresh has its own test
    stored_rows = plain_rows = 0
    first_night = None
    fell_back = []
    for night in pd.bdate_range("2026-06-01", "2026-06-19", tz="UTC"):
        fake.now = night + pd.Timedelta(hours=21)
        store = bar_store.BarStore(tmp)                                           # each night is a new process
        for ticker in ("AAA", "BBB"):
            for interval, kw in ASKS:
                fake.rows = 0
                got = fetch(store, ticker, interval, **kw)
                used, fake.rows = fake.rows, 0
                want = fetch(None, ticker, interval, **kw)
                same(got, want)
                if first_night is None or night == first_night:
                    first_night = night
                    assert used == fake.rows, "nothing stored yet: everything is downloaded"
                else:
                    stored_rows, plain_rows = stored_rows + used, plain_rows + fake.rows
            # weekly bars come from the daily ones already brought up to date by this run
            fake.rows = 0
            week = fetch(store, ticker, "1w", start_date=ANCHOR)
            assert fake.rows == 0
            same(week, fetch(None, ticker, "1w", start_date=ANCHOR))
        fell_back += [(night.date().isoformat(), c) for c in store.changed]
    assert fell_back == [("2026-06-10", "AAA 1d")], fell_back                     # the ex-date, that ticker, once
    assert stored_rows < plain_rows * 0.03, (stored_rows, plain_rows)
    print(f"ok: identical bars for {stored_rows / plain_rows:.1%} of the rows")

    # --- the allowance is used up: an error, never yesterday's bars as today's ---------------------------------------
    fake.now = pd.Timestamp("2026-06-22 21:00", tz="UTC")
    fake.refuse = "You have run out of bandwidth! You can upgrade at https://www.tiingo.com/pricing"
    try:
        fetch(bar_store.BarStore(tmp), "AAA", "1d", start_date=ANCHOR)
        raise SystemExit("a refused update must raise")
    except requests.HTTPError as e:
        assert KEY in str(e)                                                      # why the message is never printed as it is
        assert "run out of bandwidth" in _why("AAA", e) and KEY not in _why("AAA", e)
    assert KEY not in _why("AAA", requests.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: /x?token={KEY}"))
    assert _why("AAA", ValueError("No data returned for 'AAA'")) == _why("BBB", ValueError("No data returned for 'BBB'"))

    # --- ... and the next good night picks up over the hole ----------------------------------------------------------
    fake.refuse, fake.now = None, pd.Timestamp("2026-07-14 21:00", tz="UTC")
    store = bar_store.BarStore(tmp)
    for interval, kw in ASKS:
        same(fetch(store, "BBB", interval, **kw), fetch(None, "BBB", interval, **kw))
    assert store.counts["update"] == 3
    print("ok: a refusal raises, and three missed weeks are filled")

    # --- a run in the middle of a session is corrected by the next one; a corrected older bar brings everything -------
    fake.now = pd.Timestamp("2026-07-15 17:00", tz="UTC")
    last = pd.Timestamp("2026-07-15 16:00", tz="UTC")
    fake.extra["BBB", "1hour", last] = -3.0                                       # the hour still trading
    fetch(bar_store.BarStore(tmp), "BBB", "1h", start_date=ANCHOR)
    fake.extra.clear()
    fake.now = pd.Timestamp("2026-07-16 21:00", tz="UTC")
    store = bar_store.BarStore(tmp)
    same(fetch(store, "BBB", "1h", start_date=ANCHOR), fetch(None, "BBB", "1h", start_date=ANCHOR))
    assert store.counts["update"] == 1 and not store.changed
    fake.extra["BBB", "1hour", pd.Timestamp("2026-07-14 15:00", tz="UTC")] = 0.01
    fake.extra["BBB", "1hour", pd.Timestamp("2025-03-04 15:00", tz="UTC")] = 0.01
    fake.now = pd.Timestamp("2026-07-17 21:00", tz="UTC")
    store = bar_store.BarStore(tmp)
    same(fetch(store, "BBB", "1h", start_date=ANCHOR), fetch(None, "BBB", "1h", start_date=ANCHOR))
    assert store.changed == ["BBB 1h"]

    # --- an earlier start than the stored one, and an unreadable file, mean a full download ---------------------------
    store = bar_store.BarStore(tmp)
    fetch(store, "AAA", "1h", start_date="2026-01-05")
    assert store.counts["update"] == 1
    store = bar_store.BarStore(tmp)
    same(fetch(store, "AAA", "1h", start_date=ANCHOR), fetch(None, "AAA", "1h", start_date=ANCHOR))
    assert store.counts["full"] == 1
    (Path(tmp) / "1h" / "AAA.npz").write_bytes(b"not a file")
    store = bar_store.BarStore(tmp)
    same(fetch(store, "AAA", "1h", start_date=ANCHOR), fetch(None, "AAA", "1h", start_date=ANCHOR))
    assert store.counts["full"] == 1
    bar_store.REFRESH_DAYS = kept
    print("ok: partial sessions, corrections, earlier starts and broken files")

# every ticker and interval is downloaded in full once per REFRESH_DAYS, spread over the days
due = [sum(bar_store.BarStore._refresh_due(f"T{i}", "1d", pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=d)) for d in range(kept)) for i in range(400)]
assert set(due) == {1}
per_day = [sum(bar_store.BarStore._refresh_due(f"T{i}", "1d", pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=d)) for i in range(400)) for d in range(kept)]
assert max(per_day) < 20


# --- the nightly itself: the same database either way, and no database worth publishing without data -----------------
def nightly(folder, *extra):
    out, err = io.StringIO(), io.StringIO()
    argv, sys.argv = sys.argv, ["daily_snapshot", "--tickers-file", str(folder / "universe.txt"), "--intervals", "1d,1h,1w",
                                "--start-date", ANCHOR, "--log-file", str(folder / "log.jsonl"), "--db-file", str(folder / "db.sqlite"),
                                "--skip-metadata", "--skip-valuation", "--skip-macro", "--skip-news", *extra]
    os.environ["GITHUB_OUTPUT"] = str(folder / "output.txt")
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            daily_snapshot.main()
    except SystemExit as e:
        code = e.code
    finally:
        sys.argv = argv
        del os.environ["GITHUB_OUTPUT"]
        data.use_store(None)
    return code, out.getvalue(), err.getvalue()


def trades(folder):
    with contextlib.closing(sqlite3.connect(folder / "db.sqlite")) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(trades)") if r[1] not in ("id", "run_id")]
        return sorted(c.execute(f"SELECT r.interval, {', '.join('t.' + x for x in cols)} FROM trades t JOIN runs r ON r.id = t.run_id").fetchall(), key=repr)


fake = FakeTiingo(["AAA", "BBB"], first="2025-06-02")
with tempfile.TemporaryDirectory() as tmp, vendor(fake):
    a, b = Path(tmp) / "a", Path(tmp) / "b"
    for folder in (a, b):
        folder.mkdir()
        (folder / "universe.txt").write_text("AAA\nBBB\n")
    ANCHOR = "2025-06-02"
    bars = ("--bar-store", str(Path(tmp) / "bars"))
    assert nightly(a, *bars)[0] == 0
    fake.now += pd.Timedelta(days=1)
    code, out, err = nightly(a, *bars)
    assert code == 0 and nightly(b)[0] == 0
    assert len(trades(a)) > 50 and trades(a) == trades(b)
    assert (a / "output.txt").read_text() == "daily_ok=true\n" * 2 and "4 update" in out, out
    lines = (a / "log.jsonl").read_text().count("\n")

    fake.refuse = "You have run out of bandwidth!"
    fake.now += pd.Timedelta(days=1)
    (a / "output.txt").unlink()
    code, out, err = nightly(a, *bars)
    assert code == 1 and "::error" in out and "0 of 2 tickers" in out
    assert "2 of 2 tickers not fetched -- HTTP 429: You have run out of bandwidth!" in err and KEY not in out + err
    assert not (a / "output.txt").exists() and (a / "log.jsonl").read_text().count("\n") == lines
    print("ok: same trades either way; without data the run fails, logs nothing and says why")
