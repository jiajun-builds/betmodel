"""Pinnacle's openers for the whole league, whether or not our schedule has the match (D54).

The anchor capture asks about fixtures *we* know of, inside a window *we* chose.
Every proof refused since the August cutover that was not an outage came from
that: Pinnacle had the match up before our schedule did (the liguilla), under a
date our schedule had wrong (two finals-stage legs), or before our window opened
(all of round 11). By the time we asked it was priced, nobody had seen it
unpriced, and the opener was refused.

PinnAPI returns the whole league in the request we already make. So each healthy
listing is remembered: the first time an event is seen priced, its price, the
time, and the time of the healthy listing just before, which did not have it.
When the fixture reaches our schedule its opener is already here, with proof.

**The evidence is the same evidence.** "Absent from a healthy listing" is what
`_capture_pinnapi` already records as an unpriced sighting. The only change is
that it no longer needs us to have been asking about the match by name.

Keyed by event *and matchday*, so a match moved to another day is a new market
here as it is everywhere else.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta

import pandas as pd

from betmodel.dates import stamp
from betmodel.providers import pinnapi

log = logging.getLogger(__name__)

#: Entries are dropped this long after kickoff.
KEEP_DAYS = 3


def load(path: str) -> dict:
    """``{"last_listing": ..., "events": [...]}``. Unreadable is empty: it is a memory
    of evidence, and losing it costs proofs, never invents one."""
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        return {"last_listing": str(doc["last_listing"]), "events": list(doc["events"])}
    except FileNotFoundError:
        return {"last_listing": "", "events": []}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("%s unreadable (%s); starting again", os.path.basename(path), exc)
        return {"last_listing": "", "events": []}


def remember(doc: dict, events: list[dict], *, day_of, now: datetime) -> dict:
    """``doc`` after a *healthy* listing holding ``events``. The first price is never moved."""
    kept = []
    for entry in doc["events"]:
        starts = pd.to_datetime(entry["starts"], utc=True, errors="coerce")
        if pd.isna(starts) or starts > now - timedelta(days=KEEP_DAYS):
            kept.append(entry)
    known = {(str(e["event_id"]), e["matchday"]) for e in kept}
    for event in events:
        line, day = pinnapi.moneyline(event), day_of(event.get("starts"))
        key = (str(event.get("event_id")), day)
        if line is None or day is None or key in known:
            continue
        known.add(key)
        kept.append({
            "event_id": key[0], "matchday": day, "starts": str(event.get("starts")),
            "home": str(event.get("home")), "away": str(event.get("away")),
            "last_absent_at": doc["last_listing"], "first_priced_at": stamp(now),
            "odds": list(line),
        })
    return {"last_listing": stamp(now), "events": kept}


def save(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


def first_priced(doc: dict, events: list[dict], matchday: str) -> dict | None:
    """The earliest entry among a match's listings on that day: its opener.

    By id or by the feed's own team names, because Pinnacle can take a listing down
    and put the match back under a new id, and that is not a second opening.
    """
    ids = {str(e.get("event_id")) for e in events}
    names = {(str(e.get("home")), str(e.get("away"))) for e in events}
    found = [e for e in doc["events"] if e["matchday"] == matchday
             and (e["event_id"] in ids or (e["home"], e["away"]) in names)]
    return min(found, key=lambda e: e["first_priced_at"], default=None)
