"""Writes data/macro_calendar.json from the official release schedules, a year at a time.

    python -m smc_regime.macro_calendar_build            # write the file
    python -m smc_regime.macro_calendar_build --check    # compare the tables with the agencies' own pages

The file used to be seeded from a calendar feed that publishes a month ahead,
so it ran out twice. The agencies publish the whole year each autumn, so the
tables below last until December and need replacing once a year:

  * jobs, CPI, PPI, retail sales, housing starts, durable goods: the budget
    office's "Schedule of Release Dates for Principal Federal Economic
    Indicators" (PDF, https://www.whitehouse.gov/omb/, out in September or
    October). It is used for the BLS dates because bls.gov refuses scripts.
  * GDP, and personal income with the PCE price index: apps.bea.gov.
  * Fed meetings: federalreserve.gov. The minutes follow three weeks after.
  * ISM: its own rule, the first (manufacturing) and third (services)
    business day of the month at 10:00.

Times are written as New York times and stored as UTC, so the clock changes
in March and November are never worked out by hand.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from .macro import _CALENDAR_PATH

YEAR = 2027
NEW_YORK = ZoneInfo("America/New_York")
BEA_URL = "https://apps.bea.gov/API/signup/release_dates.json"
CENSUS_URL = f"https://www.census.gov/economic-indicators/calendar-listview.html?year={YEAR}"
FED_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

# One day of the month per month, January to December.
MONTHLY = [
    ("Non Farm Payrolls", "jobs", "08:30", [8, 5, 5, 2, 7, 4, 2, 6, 3, 8, 5, 3]),
    ("Consumer Price Index", "inflation", "08:30", [13, 11, 10, 13, 12, 10, 14, 11, 14, 14, 10, 10]),
    ("Producer Price Index", "inflation", "08:30", [14, 12, 12, 14, 13, 11, 15, 10, 10, 15, 12, 15]),
    ("Personal Income and PCE Price Index", "inflation", "08:30", [28, 25, 31, 29, 27, 25, 29, 25, 30, 28, 24, 22]),
    ("GDP", "other", "08:30", [28, 25, 31, 29, 27, 25, 29, 25, 30, 28, 24, 22]),
    ("Retail Sales", "other", "08:30", [15, 17, 16, 16, 14, 16, 16, 16, 16, 15, 16, 15]),
    ("Housing Starts and Building Permits", "other", "08:30", [20, 18, 17, 20, 18, 17, 20, 17, 21, 19, 17, 16]),
    ("Durable Goods Orders", "other", "08:30", [27, 25, 25, 27, 27, 25, 28, 25, 27, 27, 24, 22]),
]
# Second day of each meeting, when the decision comes out.
FED = [(1, 27), (3, 17), (4, 28), (6, 9), (7, 28), (9, 15), (10, 27), (11, 17)]
# Exchange and federal holidays that can fall in the first days of a month.
HOLIDAYS = {date(YEAR, 1, 1), date(YEAR, 7, 5), date(YEAR, 9, 6)}
# Left over from the year before.
CARRIED = [("2026-12-30", "14:00", "FOMC Minutes", "fed")]
# Said on the page as well as here: a week without one of these in the list
# is not a week without one.
NOT_COVERED = ["JOLTS Job Openings", "Michigan Consumer Sentiment", "Existing Home Sales"]


def _event(day: date, clock: str, title: str, category: str) -> dict:
    at = datetime.combine(day, datetime.strptime(clock, "%H:%M").time(), NEW_YORK).astimezone(timezone.utc)
    return {"at": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "title": title, "category": category}


def business_day(year: int, month: int, n: int) -> date:
    """The n-th business day of a month."""
    day = date(year, month, 1)
    while True:
        if day.weekday() < 5 and day not in HOLIDAYS:
            n -= 1
            if n == 0:
                return day
        day += timedelta(days=1)


def build() -> dict:
    events = [_event(date.fromisoformat(d), clock, title, cat) for d, clock, title, cat in CARRIED]
    for title, category, clock, days in MONTHLY:
        events += [_event(date(YEAR, m, d), clock, title, category) for m, d in enumerate(days, 1)]
    for month, day in FED:
        meeting = date(YEAR, month, day)
        events += [_event(meeting, "14:00", "Fed Interest Rate Decision", "fed"),
                   _event(meeting, "14:30", "Fed Press Conference", "fed"),
                   _event(meeting + timedelta(days=21), "14:00", "FOMC Minutes", "fed")]
    for month in range(1, 13):
        events += [_event(business_day(YEAR, month, 1), "10:00", "ISM Manufacturing PMI", "other"),
                   _event(business_day(YEAR, month, 3), "10:00", "ISM Services PMI", "other")]
    return {
        "source": f"Official {YEAR} release schedules (OMB, BLS, BEA, Census, Federal Reserve); ISM by its business-day rule",
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z"),
        "covers_through": f"{YEAR}-12-31",
        "not_covered": NOT_COVERED,
        "events": sorted(events, key=lambda e: (e["at"], e["title"])),
    }


def check() -> list[str]:
    """Where the tables disagree with the agencies' own pages. BLS is not asked: it refuses scripts."""
    headers, wrong = {"User-Agent": "Mozilla/5.0"}, []
    table = {title: [date(YEAR, m, d) for m, d in enumerate(days, 1)] for title, _, _, days in MONTHLY}

    bea = requests.get(BEA_URL, headers=headers, timeout=30).json()
    for title, name in (("GDP", "Gross Domestic Product"), ("Personal Income and PCE Price Index", "Personal Income and Outlays")):
        theirs = [datetime.fromisoformat(x) for x in bea[name]["release_dates"]]
        theirs = sorted({x.astimezone(NEW_YORK).date() for x in theirs if x.year == YEAR})
        if theirs != table[title]:
            wrong.append(f"{title}: {theirs}")

    page = requests.get(CENSUS_URL, headers=headers, timeout=30).text
    rows = [[re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", c))).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
            for r in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S)]
    for title, start in (("Retail Sales", "Advance Monthly Sales for Retail"), ("Housing Starts and Building Permits", "New Residential Construction"),
                         ("Durable Goods Orders", "Advance Report on Durable Goods")):
        theirs = sorted({datetime.strptime(r[1], "%B %d, %Y").date() for r in rows if len(r) > 2 and r[0].startswith(start)})
        theirs = [d for d in theirs if d.year == YEAR]
        if theirs != table[title]:
            wrong.append(f"{title}: {theirs}")

    text = re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", " ", requests.get(FED_URL, headers=headers, timeout=30).text)))
    text = text[text.index(f"{YEAR} FOMC Meetings"):]
    text = text[:text.index("Note:")]
    theirs = [(datetime.strptime(m, "%B").month, int(d)) for m, d in re.findall(r"([A-Z][a-z]+) \d{1,2}-(\d{1,2})", text)]
    if theirs != FED:
        wrong.append(f"Fed meetings: {theirs}")
    return wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only compare the tables with the agencies' pages")
    args = parser.parse_args()
    if args.check:
        wrong = check()
        print("\n".join(wrong) or "the tables match BEA, Census and the Fed")
        raise SystemExit(bool(wrong))
    calendar = build()
    with open(_CALENDAR_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(calendar, f, indent=2)
        f.write("\n")
    print(f"{len(calendar['events'])} events through {calendar['covers_through']}")


if __name__ == "__main__":
    main()
