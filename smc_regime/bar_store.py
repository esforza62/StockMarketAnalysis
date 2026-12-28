"""Price bars kept between nightly runs, so a night downloads only what is new.

WHY THIS EXISTS. The nightly asked Tiingo for every ticker's whole history,
every night: daily bars since 2019 (twice, 1w is resampled from them), hourly
since 2019 and two years of 15m. That is roughly 2 GB a run against a 40 GB
monthly allowance, so around the 25th the allowance was gone and every later
run that month came back empty (2026-11-25..27, 2026-12-24 and 25).

THE RULE THAT KEEPS IT RIGHT. Each update downloads the last OVERLAP_DAYS
again and compares them with what is stored. Daily bars are split- and
dividend-adjusted, so ONE dividend rewrites every earlier price of that
ticker: appending the new bar to the old ones would leave a false step in the
series that nothing downstream could see. If any overlapping price moved, the
ticker's whole history is downloaded again. The newest stored session is not
part of that check -- it may have been saved before its final correction --
and is simply replaced.

Vendors also correct old bars without touching the last week, so every ticker
is downloaded in full once per REFRESH_DAYS, on its own day, a few a night.

An update that fails raises, exactly as the plain download does. Yesterday's
stored bars are never handed out as today's.

The stored files are Tiingo's data and this repository is public: the
workflow encrypts them before they go to the Actions cache.
"""
from __future__ import annotations

import os
import threading
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

COLUMNS = ("Open", "High", "Low", "Close", "Volume")
PRICES = ("Open", "High", "Low", "Close")
OVERLAP_DAYS = 7
REFRESH_DAYS = 60
SAME = 1e-7          # relative; the vendor's own rounding noise is far below, the smallest dividend far above
VERSION = 1

Download = Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame]


class BarStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.counts: Counter = Counter()                  # full / update / same run, for the log
        self.changed: list[str] = []                      # tickers whose old prices moved
        self._done: set[Path] = set()                     # brought up to date by this run
        self._lock = threading.Lock()

    def _path(self, ticker: str, interval: str) -> Path:
        return self.root / interval / f"{ticker.upper().replace('/', '_')}.npz"

    def get(self, ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp, download: Download) -> pd.DataFrame:
        """What download(start, end) would return, from the stored bars plus the last few days."""
        path = self._path(ticker, interval)
        stored = self._read(path)
        if stored is not None and stored[1] > start:       # it doesn't reach back far enough
            stored = None

        if stored is not None and path in self._done:
            self._count("same run")
            return stored[0][stored[0].index >= start]

        df = None
        if stored is not None and not self._refresh_due(ticker, interval, end):
            df = self._update(ticker, interval, stored[0], start, end, download)
        if df is None:
            df = download(start, end)
            self._count("full")
        else:
            self._count("update")
        df = df[df.index >= start]
        if not df.empty:
            if self._write(path, df, start):
                with self._lock:
                    self._done.add(path)
            else:
                self._count("not saved")                   # tonight's bars are fine; the next run downloads more
        return df

    def _update(self, ticker, interval, old, start, end, download) -> pd.DataFrame | None:
        """The stored bars with the last days replaced, or None when the whole history has to come again."""
        if old.empty:
            return None
        last_day = old.index[-1].normalize()
        since = max(last_day - pd.Timedelta(days=OVERLAP_DAYS), start.normalize())
        new = download(since, end)
        settled = old[(old.index >= since) & (old.index < last_day)]
        if settled.empty:                                  # nothing to check against
            return None
        both = settled.index.intersection(new.index)
        moved = len(both) != len(settled) or not np.allclose(
            settled.loc[both, list(PRICES)].to_numpy(float), new.loc[both, list(PRICES)].to_numpy(float), rtol=SAME, atol=0)
        if moved:
            with self._lock:
                self.changed.append(f"{ticker} {interval}")
            return None
        keep = old[old.index < min(since, new.index[0])]
        keep.index = keep.index.as_unit(new.index.unit)
        out = pd.concat([keep, new]).sort_index()
        out.index.name = new.index.name
        return out

    @staticmethod
    def _refresh_due(ticker: str, interval: str, end: pd.Timestamp) -> bool:
        return zlib.crc32(f"{ticker} {interval}".encode()) % REFRESH_DAYS == end.toordinal() % REFRESH_DAYS

    def _count(self, what: str) -> None:
        with self._lock:
            self.counts[what] += 1

    def _read(self, path: Path) -> tuple[pd.DataFrame, pd.Timestamp] | None:
        """(bars, the start they were asked from); None when absent or unreadable -- then it is downloaded."""
        try:
            with np.load(path, allow_pickle=False) as z:
                if int(z["version"]) != VERSION:
                    return None
                index = pd.DatetimeIndex(pd.to_datetime(z["time"], unit="ns", utc=True), name="date").as_unit(str(z["unit"]))
                return pd.DataFrame({c: z[c] for c in COLUMNS}, index=index), pd.Timestamp(int(z["start"]), tz="UTC")
        except FileNotFoundError:
            return None
        except Exception:
            return None

    def _write(self, path: Path, df: pd.DataFrame, start: pd.Timestamp) -> bool:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, version=VERSION, start=start.value, unit=df.index.unit,
                                time=df.index.as_unit("ns").asi8, **{c: df[c].to_numpy() for c in COLUMNS})
        for wait in (0.1, 0.5, 2.0, None):                 # Windows: a virus scanner may hold the new file a moment
            try:
                os.replace(tmp, path)
                return True
            except OSError:
                if wait is None:
                    return False
                time.sleep(wait)
        return False

    def summary(self) -> str:
        text = "bars: " + ", ".join(f"{self.counts[k]} {k}" for k in ("update", "full", "same run"))
        if self.counts["not saved"]:
            text += f", {self.counts['not saved']} not saved"
        if self.changed:
            text += f"; old prices changed for {len(self.changed)}: " + ", ".join(sorted(self.changed)[:12]) + (" ..." if len(self.changed) > 12 else "")
        return text
