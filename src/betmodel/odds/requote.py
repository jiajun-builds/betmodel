"""Ask a bet book its price again when the anchor lands (D51), and judge on it (D56).

A signal exists from the moment Pinnacle's opener arrives, but it is priced on
the bet book's *opener*, which may be days older. On the Liga MX record to
December 2026, 43% of Duel's openers were more than six hours old by then and
34% more than a day. Whether that price could still be taken is not something
the record can answer, so its CLV may be measured against a price nobody could
have bet. This writes down what the book was actually offering at that moment.

**The engine judges the edge on it.** Rows go to ``bet_requote.csv``, and where one
exists its price replaces the opener's in the signal. The match table and CLV
research keep the opener: `reduce` does not read this.

**Only where the opener is stale.** A book that opened with the anchor, or after
it, needs no second look; its opener is the price that was on offer.

**One request, and only soon after the anchor.** The opener's row carries the
provider's event id, so no listing is needed. A fixture not answered within
``WINDOW_MINUTES`` is let go, because a price from an hour later answers a
different question.

**Record-only** (``odds.open.record_after_anchor``, D66) asks the same question and
writes the answer to ``bet_recheck.csv``, which nothing that decides reads. There a
book that answers without a price is written down too, with ``survived`` blank: left
out, the prices that vanished would be missing from the count of those that lasted.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from betmodel import paths
from betmodel.config.schema import LeagueConfig
from betmodel.dates import local_matchday, stamp
from betmodel.odds import capture_store
from betmodel.odds.capture_open import RECALLED_REASON_SUFFIX
from betmodel.providers import http, oddsapiio

log = logging.getLogger(__name__)

PROVIDER = "oddsapiio"
#: How long after the anchor a re-quote still describes the moment it landed.
#: Room for a failed request and the next few ticks, and no more.
WINDOW_MINUTES = 30
#: An opener this close behind the anchor is the price on offer already.
FRESH_MINUTES = 5

COLUMNS = [
    "home_team", "away_team", "matchday", "kickoff_utc", "bookmaker", "event_id",
    "open_at", "open_home_odds", "open_draw_odds", "open_away_odds",
    "anchor_at", "requoted_at", "home_odds", "draw_odds", "away_odds", "last_update",
]
#: Record-only adds the sides still on offer at the opener's price or better.
RECHECK_COLUMNS = [*COLUMNS, "survived"]
SIDES = ("home", "draw", "away")


def load(path: str, columns: list[str] = COLUMNS) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=columns)


def survived(row: dict, prices: dict) -> str:
    """The sides a reader could still have taken at the opener's price, or ``none``."""
    still = [s for s in SIDES
             if float(prices[f"{s}_odds"]) >= float(row[f"open_{s}_odds"]) - 1e-9]
    return " ".join(still) or "none"


def latest(path: str) -> dict[tuple[str, str, str, str], dict]:
    """``(home, away, matchday, book) -> `` prices, in the shape `collapse_opens` uses."""
    out = {}
    for r in load(path).itertuples():
        prices = [pd.to_numeric(v, errors="coerce")
                  for v in (r.home_odds, r.draw_odds, r.away_odds)]
        at = pd.to_datetime(r.requoted_at, utc=True, errors="coerce")
        if pd.isna(at) or any(pd.isna(p) or p <= 1 for p in prices):
            continue
        out[(r.home_team, r.away_team, r.matchday, r.bookmaker)] = {
            **dict(zip(("home_odds", "draw_odds", "away_odds"), map(float, prices))),
            "captured_at": at, "last_update": r.last_update,
        }
    return out


def _landed(row) -> pd.Timestamp:
    """When we first held the anchor: its capture, or its adoption (D54)."""
    _, found, adopted = str(row.capture_reason).partition(RECALLED_REASON_SUFFIX)
    at = pd.to_datetime(adopted.strip(), utc=True, errors="coerce") if found else pd.NaT
    return row.fetched_at if pd.isna(at) else at


def wanted(config: LeagueConfig, history: pd.DataFrame, done: pd.DataFrame,
           now: datetime) -> list[dict]:
    """Bet-book openers that were already stale when the anchor landed just now."""
    if history.empty:
        return []
    opens = history[history["snapshot_type"] == "open"].copy()
    for column in ("commence_time", "fetched_at"):
        opens[column] = pd.to_datetime(opens[column], utc=True, format="ISO8601",
                                       errors="coerce")
    opens = opens.dropna(subset=["commence_time", "fetched_at"])
    opens = opens[opens["commence_time"] > now].sort_values("fetched_at")
    if opens.empty:
        return []
    opens["matchday"] = [local_matchday(k.to_pydatetime(), config.timezone)
                         for k in opens["commence_time"]]
    key = ["home_team", "away_team", "matchday", "bookmaker"]
    opens = opens.drop_duplicates(key, keep="first")

    anchors = {
        (r.home_team, r.away_team, r.matchday): _landed(r)
        for r in opens[opens["bookmaker"] == config.signals.debias.anchor_book].itertuples()
        if timedelta(0) <= now - _landed(r) <= timedelta(minutes=WINDOW_MINUTES)
    }
    books = {b.key for b in config.odds.bet_books if b.provider == PROVIDER and b.poll_interval_minutes}
    have = set(done[key].itertuples(index=False, name=None))
    out = []
    for r in opens[opens["bookmaker"].isin(books)].itertuples():
        anchor_at = anchors.get((r.home_team, r.away_team, r.matchday))
        if anchor_at is None or (r.home_team, r.away_team, r.matchday, r.bookmaker) in have:
            continue
        if anchor_at - r.fetched_at <= timedelta(minutes=FRESH_MINUTES):
            continue
        out.append({
            "home_team": r.home_team, "away_team": r.away_team, "matchday": r.matchday,
            "kickoff_utc": stamp(r.commence_time.to_pydatetime()),
            "bookmaker": r.bookmaker, "event_id": str(r.event_id).split(":", 1)[-1],
            "open_at": stamp(r.fetched_at.to_pydatetime()),
            "open_home_odds": r.home_odds, "open_draw_odds": r.draw_odds,
            "open_away_odds": r.away_odds,
            "anchor_at": stamp(anchor_at.to_pydatetime()),
        })
    return out


def requote(
    league: str,
    config: LeagueConfig,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
    history_path: str | None = None,
    requote_path: str | None = None,
    client: oddsapiio.OddsApiIoClient | None = None,
) -> dict[str, int]:
    """One pass. A provider's refusal is reported and survived: this is a nicety."""
    stats = {"wanted": 0, "requoted": 0, "requests": 0}
    recording = config.odds.open.record_after_anchor
    if not (config.odds.open.requote_after_anchor or recording):
        return stats
    now = now or datetime.now(timezone.utc)
    lp = paths.for_league(league)
    path = requote_path or (lp.bet_recheck_csv if recording else lp.bet_requote_csv)
    columns = RECHECK_COLUMNS if recording else COLUMNS
    done = load(path, columns)
    rows = wanted(config, capture_store.load_history(history_path or lp.capture_history_csv),
                  # Asked until it gives a price; a blank on file is not an answer.
                  done[done["home_odds"] != ""], now)
    stats["wanted"] = len(rows)
    if not rows or dry_run:
        return stats

    provider = config.odds.providers[PROVIDER]
    books = {b.key: oddsapiio.Book(b.provider_name or b.key, b.key)
             for b in config.odds.bet_books if b.provider == PROVIDER and b.poll_interval_minutes}
    answered: list[dict] = []
    blank: list[dict] = []
    try:
        client = client or oddsapiio.OddsApiIoClient(
            provider.require("league_slugs"),
            sport=provider.get("sport", "football"),
            base_url=provider.get("base_url", oddsapiio.BASE_URL),
            credential=provider.get("credential", "default"),
            # The capture before it has had its share of the tick.
            max_park_seconds=0.0, max_transient_retries=0,
        )
        for batch in client.iter_batches(sorted({r["event_id"] for r in rows})):
            if client.requests >= config.odds.open.max_requests:
                break
            quoted = {str(q.get("id", q.get("eventId", ""))): q
                      for q in client.multi_odds(batch, tuple(books.values()))}
            for row in rows:
                quote = quoted.get(row["event_id"])
                prices = quote and oddsapiio.extract_ml(quote, books[row["bookmaker"]])
                if prices:
                    answered.append({**row, "requoted_at": stamp(now), **{
                        k: prices.get(k, "") for k in
                        ("home_odds", "draw_odds", "away_odds", "last_update")},
                        **({"survived": survived(row, prices)} if recording else {})})
                elif recording and row["event_id"] in batch:
                    blank.append({**row, "requoted_at": stamp(now)})
    except (oddsapiio.RateLimited, oddsapiio.EntitlementError, http.HttpError) as exc:
        log.warning("%s: re-quote refused, %s; tried again while the anchor is under "
                    "%d minutes old", league, exc, WINDOW_MINUTES)
    finally:
        stats["requests"] = client.requests if client is not None else 0
        if answered or blank:
            pd.concat([done, pd.DataFrame(answered + blank).reindex(columns=columns)],
                      ignore_index=True).to_csv(path, index=False)
    stats["requoted"] = len(answered)
    if len(answered) < len(rows):
        got = {(a["home_team"], a["away_team"], a["bookmaker"]) for a in answered}
        log.warning("%s: no price to re-quote for %s", league,
                    [f"{r['home_team']} v {r['away_team']} ({r['bookmaker']})" for r in rows
                     if (r["home_team"], r["away_team"], r["bookmaker"]) not in got])
    return stats
