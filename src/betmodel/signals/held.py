"""The bets the reader is holding: alerted, delivered, and not withdrawn since.

Kept under ``sent`` in ``data/<league>/alert_outbox.json``, which the notifier writes
(:mod:`betmodel.notify.telegram`) and the engine reads. The published signals file cannot
play this part: it says what was decided, not what arrived, it forgets a match whose date
moves, and two workflows rewrite it.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

#: Two kickoffs of one ordered pair this close are one match whose date moved. In the 2026
#: captures every date correction was 1-2 days, the shortest postponement 4, and the
#: shortest gap between two different meetings 20.
SAME_MATCH = timedelta(days=3)


def _moment(text: str) -> datetime:
    return datetime.fromisoformat(str(text).replace("Z", "+00:00"))


def same_match(entry: dict, home: str, away: str, kickoff: datetime) -> bool:
    return (entry["home_team"], entry["away_team"]) == (home, away) \
        and abs(_moment(entry["kickoff_utc"]) - kickoff) <= SAME_MATCH


def load(path: str) -> list[dict]:
    """The bets delivered and still standing. Empty when none, or when unreadable."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            entries = json.load(handle).get("sent", [])
        for entry in entries:
            _moment(entry["kickoff_utc"]), entry["home_team"], entry["away_team"]
            entry["side"], entry["book"]
        return entries
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        log.warning("delivered bets in %s are unreadable (%s); treating as none", path, exc)
        return []


def entry(signal: dict, sent_at: str) -> dict:
    bet = signal["bet"]
    return {
        "home_team": signal["home_team"], "away_team": signal["away_team"],
        "kickoff_utc": signal["kickoff_utc"], "side": bet["side"], "book": bet["book"],
        "odds": bet["odds"], "sent_at": sent_at,
    }


def holds(entries: list[dict], signal: dict, *, any_book: bool = False) -> list[dict]:
    """The entries that are this row's bet: same match, side and book."""
    bet = signal.get("bet") or {}
    return [
        e for e in entries
        if e["side"] == bet.get("side") and (any_book or e["book"] == bet.get("book"))
        and same_match(e, signal["home_team"], signal["away_team"], _moment(signal["kickoff_utc"]))
    ]


def current(entries: list[dict], now: datetime) -> list[dict]:
    """Without the matches long over. Kept past kickoff so a late date change is seen."""
    return [e for e in entries if _moment(e["kickoff_utc"]) + SAME_MATCH > now]
