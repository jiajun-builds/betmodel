#!/usr/bin/env python3
"""Is there something the published signals have not said yet? Writes ``due`` for the workflow.

A price is stored once and its tick republishes. If that publish fails, nothing asked again
until the next new price, often hours later, and by then the bet is too old to announce
(``signals.max_price_age_hours``). So every tick asks: is a stored price newer than the
published file, or did Telegram refuse an alert in the last few hours?
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from betmodel import paths
from betmodel.config import available_leagues, load_league
from betmodel.dates import stamp
from betmodel.odds import capture_store

#: How long a refused alert is retried on idle ticks. After it, the next republish retries.
RETRY_FOR = timedelta(hours=3)


def reason(league: str, now: datetime) -> str:
    """Why this league should be republished, or '' when it need not be."""
    lp = paths.for_league(league)
    if not load_league(league).publish.published or not os.path.exists(lp.public_json("signals")):
        return ""
    with open(lp.public_json("signals"), encoding="utf-8") as handle:
        published = pd.Timestamp(json.load(handle)["generated_at"])
    history = capture_store.load_history(lp.capture_history_csv)
    if len(history):
        newest = pd.to_datetime(history["fetched_at"], utc=True, format="ISO8601", errors="coerce").max()
        if newest > published:
            return f"a price from {stamp(newest)} is not in the file from {stamp(published)}"
    if os.path.exists(lp.alert_outbox_json):
        with open(lp.alert_outbox_json, encoding="utf-8") as handle:
            pending = json.load(handle).get("pending", [])
        if any(pd.Timestamp(e["failed_at"]) > now - RETRY_FOR for e in pending if e.get("failed_at")):
            return "an alert Telegram refused is still owed"
    return ""


def main(argv: list[str]) -> int:
    leagues = available_leagues() if argv[:1] in ([], ["all"]) else argv[:1]
    due = False
    for league in leagues:
        why = reason(league, datetime.now(timezone.utc))
        if why:
            due = True
            print(f"{league}: republish, {why}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(f"due={'true' if due else 'false'}\n")
    print("due" if due else "nothing owed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
