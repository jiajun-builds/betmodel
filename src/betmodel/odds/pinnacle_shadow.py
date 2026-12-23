"""Watch Pinnacle through PinnAPI beside the real capture, and touch nothing (D48).

The question this answers is whether PinnAPI can replace The Odds API as the
anchor's source, and the answer has to come from the two side by side. So every
fixture the anchor is watching is watched here too, on its own cadence, and the
outcome is written to ``pinnacle_shadow.csv``: when PinnAPI showed it unpriced,
when it first showed a price, and what price. Comparing that file with
``odds_capture_history.csv`` and ``capture_watch.csv`` says how late The Odds
API is and whether PinnAPI's prices are Pinnacle's.

**It changes nothing.** It does not write the capture history, the watch, or
any published file, and nothing that decides reads what it writes. A shadow
that could alter a proof would not be a shadow.

**An absence is evidence only when the listing could have shown it.** The same
rules as the real anchor capture, because a false "unpriced" is what makes a
late price look like an opener, and measuring that is the point:

* a feed PinnAPI marks ``stale`` records nothing;
* a listing with none of the league's events records nothing -- a missing
  league and an unpriced league look the same from here;
* a listed event whose team names do not map withholds every fixture it could
  be, and an unmapped name is logged so the mapping can be filled in;
* a pairing listed on another day is not unpriced on this one.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import pandas as pd

from betmodel import paths, teams
from betmodel.config.schema import LeagueConfig
from betmodel.dates import local_matchday, stamp
from betmodel.fixtures.upcoming import Fixture, load_upcoming
from betmodel.odds.capture_open import (
    TIMER_TICK_MINUTES,
    _event_matchday,
    captured_open_books,
    in_window,
)
from betmodel.providers import pinnapi

log = logging.getLogger(__name__)

PROVIDER = "pinnapi"
DEFAULT_INTERVAL = 20

COLUMNS = [
    "home_team", "away_team", "matchday", "kickoff_utc",
    "first_absent_at", "last_absent_at",
    "first_priced_at", "home_odds", "draw_odds", "away_odds",
    "event_id", "api_home_team", "api_away_team", "api_starts",
]


def load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in COLUMNS:
        if column not in frame:
            frame[column] = ""
    return frame[COLUMNS]


def due(now: datetime, interval: int) -> bool:
    """On the timer's grid, as `capture_open.books_due` paces the books."""
    minutes = now.hour * 60 + now.minute
    return (minutes - minutes % TIMER_TICK_MINUTES) % interval == 0


def watched_fixtures(
    league: str,
    config: LeagueConfig,
    shadow: pd.DataFrame,
    *,
    now: datetime,
    history_path: str | None = None,
    fixtures_path: str | None = None,
) -> list[tuple[Fixture, str]]:
    """Fixtures the anchor would be asked about, not yet priced in the shadow.

    The anchor's own window (`in_window`, D47), so the two sources are asked
    about the same fixtures. Priced is judged by the shadow alone: the point is
    to see PinnAPI's first price even where The Odds API already has one.
    """
    anchor = config.odds.book(config.signals.debias.anchor_book)
    opened = captured_open_books(league, config, history_path=history_path)
    priced = {
        (r.home_team, r.away_team, r.matchday)
        for r in shadow.itertuples() if r.first_priced_at
    }
    out = []
    for fixture in load_upcoming(fixtures_path or paths.for_league(league).upcoming_fixtures_csv):
        if fixture.kickoff <= now:
            continue
        day = local_matchday(fixture.kickoff, config.timezone)
        key = (fixture.home, fixture.away, day)
        if key in priced:
            continue
        if not in_window(anchor, config, kickoff=fixture.kickoff, now=now,
                         opened_by=opened.get(key, set())):
            continue
        out.append((fixture, day))
    return out


def watch(
    league: str,
    config: LeagueConfig,
    *,
    now: datetime | None = None,
    force: bool = False,
    dry_run: bool = False,
    client: pinnapi.PinnapiClient | None = None,
    history_path: str | None = None,
    fixtures_path: str | None = None,
    shadow_path: str | None = None,
) -> dict[str, int]:
    """One shadow tick for one league. Never raises for a provider's refusal."""
    now = now or datetime.now(timezone.utc)
    stats = {"watched": 0, "requests": 0, "absent": 0, "priced": 0, "withheld": 0}
    provider = config.odds.providers.get(PROVIDER)
    if provider is None:
        return stats
    anchor = config.signals.debias.anchor_book
    if anchor and config.odds.book(anchor).provider == PROVIDER:
        log.info("%s/pinnapi: the anchor itself reads PinnAPI (D49); no shadow", league)
        return stats
    interval = int(provider.get("poll_interval_minutes", DEFAULT_INTERVAL))
    if not force and not due(now, interval):
        log.info("%s/pinnapi: not due this tick, spending nothing", league)
        return stats
    if not pinnapi.api_key(required=False):
        log.warning("%s/pinnapi: %s is not set; the shadow is not watching",
                    league, pinnapi.KEY_ENV)
        return stats

    path = shadow_path or paths.for_league(league).pinnacle_shadow_csv
    shadow = load(path)
    fixtures = watched_fixtures(league, config, shadow, now=now,
                                history_path=history_path, fixtures_path=fixtures_path)
    stats["watched"] = len(fixtures)
    if not fixtures:
        log.info("%s/pinnapi: nothing to watch, spending nothing", league)
        return stats
    if dry_run:
        return stats

    try:
        payload, stats["requests"] = pinnapi.soccer_snapshot(now, client=client)
    except (pinnapi.RateLimited, pinnapi.Unavailable) as exc:
        log.warning("%s/pinnapi: refused, %s; recording nothing", league, exc)
        return stats
    if payload.get("stale"):
        log.warning("%s/pinnapi: the prematch feed is stale (last change %s); an "
                    "absence proves nothing, recording nothing",
                    league, payload.get("last_change"))
        return stats

    events = pinnapi.league_events(
        payload, league_id=provider.get("league_id"), league_name=provider.get("league_name"))
    if not events:
        log.warning("%s/pinnapi: no %s events in a listing of %d; a missing league "
                    "and an unpriced one look alike, recording nothing", league,
                    provider.get("league_id") or provider.get("league_name"),
                    len(payload.get("events") or []))
        return stats

    mapping = teams.for_league(league)
    by_pair: dict[tuple[str, str], list[tuple[dict, str | None]]] = {}
    unnamed: list[tuple[str | None, str | None]] = []
    unmapped: set[str] = set()
    for event in events:
        home = mapping.to_standard(str(event.get("home") or ""))
        away = mapping.to_standard(str(event.get("away") or ""))
        for raw, std in ((event.get("home"), home), (event.get("away"), away)):
            if std is None:
                unmapped.add(str(raw))
        if not (home and away):
            unnamed.append((home, away))
            continue
        day = _event_matchday(event.get("starts"), config.timezone)
        by_pair.setdefault((home, away), []).append((event, day))
    if unmapped:
        log.warning("%s/pinnapi: unmapped team name(s) %s; add them to the "
                    "pinnapi_team column", league, sorted(unmapped))

    stamp_now = stamp(now)
    updates: dict[tuple[str, str, str], dict] = {}
    for fixture, day in fixtures:
        listed = by_pair.get(fixture.key, [])
        event = next((e for e, d in listed if d is None or d == day), None)
        row = {"home_team": fixture.home, "away_team": fixture.away, "matchday": day,
               "kickoff_utc": stamp(fixture.kickoff)}
        prices = pinnapi.moneyline(event) if event is not None else None
        if prices is not None:
            row.update(first_priced_at=stamp_now,
                       home_odds=str(prices[0]), draw_odds=str(prices[1]),
                       away_odds=str(prices[2]), event_id=str(event.get("event_id")),
                       api_home_team=str(event.get("home")),
                       api_away_team=str(event.get("away")),
                       api_starts=str(event.get("starts")))
            stats["priced"] += 1
        elif event is None and listed:
            log.warning("%s/pinnapi: %s v %s is listed on %s, not %s; no absence "
                        "recorded", league, fixture.home, fixture.away,
                        sorted({str(d) for _, d in listed}), day)
            stats["withheld"] += 1
            continue
        elif event is None and any(
            (h is None or h == fixture.home) and (a is None or a == fixture.away)
            for h, a in unnamed
        ):
            stats["withheld"] += 1
            continue
        else:
            row["last_absent_at"] = stamp_now
            stats["absent"] += 1
        updates[(fixture.home, fixture.away, day)] = row

    if updates:
        _write(path, shadow, updates)
    log.info("%s/pinnapi: %s", league, stats)
    return stats


def _write(path: str, shadow: pd.DataFrame, updates: dict) -> None:
    rows = {(r["home_team"], r["away_team"], r["matchday"]): dict(r)
            for r in shadow.to_dict("records")}
    for key, update in updates.items():
        row = rows.setdefault(key, {c: "" for c in COLUMNS})
        row["home_team"], row["away_team"], row["matchday"] = key
        row["kickoff_utc"] = update["kickoff_utc"]
        if update.get("last_absent_at"):
            row["first_absent_at"] = row["first_absent_at"] or update["last_absent_at"]
            row["last_absent_at"] = update["last_absent_at"]
        if update.get("first_priced_at") and not row["first_priced_at"]:
            for column in ("first_priced_at", "home_odds", "draw_odds", "away_odds",
                           "event_id", "api_home_team", "api_away_team", "api_starts"):
                row[column] = update[column]
    frame = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    frame = frame.sort_values(["kickoff_utc", "home_team"], kind="stable")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")
