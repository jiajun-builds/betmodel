"""Write the canonical contract.

Every file is validated before it is written, not after. A payload that would
mislead a consumer never reaches the tree at all, which matters because the tree
is served straight from the repository and a bad file is live the moment it is
committed.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import pandas as pd

from betmodel import paths
from betmodel.config import load_all
from betmodel.config.schema import LeagueConfig
from zoneinfo import ZoneInfo

from betmodel.dates import parse_date_only_series
from betmodel.fixtures.sync import KICKOFF_COLUMN
from betmodel.publish import contract
from betmodel.signals.engine import Signal, make_fixture_id
from betmodel.signals.opener_check import OpenerCheck
from betmodel.fixtures.upcoming import load_upcoming
from betmodel.odds import capture_status

log = logging.getLogger(__name__)


def _write(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1, sort_keys=False)
        handle.write("\n")


def _envelope(config: LeagueConfig, generated_at: datetime, key: str, rows: list) -> dict:
    return {
        "schema": contract.SCHEMA_VERSION,
        "league": config.id,
        "generated_at": contract.utc(generated_at),
        key: rows,
    }


# --------------------------------------------------------------------------- #
# signals
# --------------------------------------------------------------------------- #

def signals_payload(
    config: LeagueConfig, signals: list[Signal], generated_at: datetime
) -> dict:
    rows = []
    for signal in signals:
        judged = signal.top_quote
        best = signal.best.get(signal.pick) if signal.fires else None
        rows.append({
            "fixture_id": signal.fixture_id,
            "kickoff_utc": contract.utc(signal.kickoff),
            "round": signal.round,
            "home_team": signal.home_team,
            "away_team": signal.away_team,
            "model": {
                "home": signal.probabilities[0],
                "draw": signal.probabilities[1],
                "away": signal.probabilities[2],
                "method": signal.debias_method,
                # Why the anchor was admitted, when there is one: "observed",
                # "exempt" or "legacy". `method` says the correction ran; this
                # says what it was allowed to run on, which is a different
                # question and the one a reader checking calibration is asking.
                "anchor_proof": signal.anchor_proof or None,
            },
            "quotes": [
                {
                    "book": q.book, "side": q.side, "odds": q.odds, "ev": q.ev,
                    "captured_at": q.captured_at or None,
                    "last_update": q.last_update or None,
                    "proof": q.proof or None,
                }
                for q in signal.quotes
            ],
            "best": {
                side: {"book": b.book, "odds": b.odds, "ev": b.ev}
                for side, b in signal.best.items()
            },
            # The price this row was JUDGED on, whether or not it cleared. Named
            # rather than implied, because the pre-merge shape expressed the same
            # distinction by which field you happened to read.
            "judged": (
                {
                    "side": signal.top_side, "book": judged.book, "odds": judged.odds,
                    "ev": judged.ev, "proof": judged.proof or None,
                    "captured_at": judged.captured_at or None,
                }
                if judged else None
            ),
            # The price to actually BET. Absent unless the row fires.
            "bet": (
                {
                    "side": signal.pick, "book": best.book, "odds": best.odds,
                    "ev": best.ev, "books": list(signal.books),
                }
                if best else None
            ),
            # The lowest price per side that clears this league's bar, null where
            # none would. The draw has one even where `allow_draw` is off and it cannot
            # fire. Published so no consumer works it out from `ev_min` (D62).
            "min_odds": {side: signal.min_odds.get(side) for side in contract.SIDES},
            # What Pinnacle's opener says of these prices. Information for the reader:
            # it decides nothing, and is null where the opener is already in `model` (D67).
            "opener": _opener(signal.opener),
            "state": signal.state,
        })
    payload = _envelope(config, generated_at, "signals", rows)
    contract.validate_signals(payload)
    return payload


def _opener(check: OpenerCheck | None) -> dict | None:
    if check is None:
        return None
    return {
        "book": check.book,
        "status": check.status,
        "captured_at": check.captured_at or None,
        "sides": {
            side: {"fair": check.fair[side], "agrees": check.agrees[side]}
            for side in contract.SIDES
        } if check.fair else None,
    }


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #

def results_payload(
    league: str, config: LeagueConfig, generated_at: datetime, *, window_days: int = 180
) -> dict:
    """Played matches, so a consumer can settle a signal without guessing.

    The absence of this is why a downstream board had to decide a match was over
    from the clock. Facts only: the scoreline and whether it has been played,
    never a settled bet outcome. Settling belongs to whoever placed the bet.
    """
    frame = pd.read_csv(paths.for_league(league).matches_csv)
    frame["MatchDate"] = parse_date_only_series(frame["Date"])

    # Prefer the explicit kickoff where the fixture stage has recorded one. The
    # Date column cannot be trusted to mean a particular timezone: one history
    # carries league-local, UK-local and UTC rows depending on which source
    # backfilled them, and the identifier published here has to agree with the
    # one the signal used or the join between a signal and its outcome breaks.
    zone = ZoneInfo(config.timezone)
    if KICKOFF_COLUMN in frame.columns:
        explicit = pd.to_datetime(frame[KICKOFF_COLUMN], utc=True, errors="coerce")
        local = explicit.dt.tz_convert(zone).dt.tz_localize(None).dt.normalize()
        frame["MatchDate"] = local.fillna(frame["MatchDate"])

    cutoff = frame["MatchDate"].max() - pd.Timedelta(days=window_days)
    frame = frame[frame["MatchDate"] >= cutoff]

    rows = []
    for record in frame.itertuples(index=False):
        home_goals = getattr(record, "HG", None)
        away_goals = getattr(record, "AG", None)
        played = pd.notna(home_goals) and pd.notna(away_goals)
        date = record.MatchDate
        raw_round = getattr(record, "Round", None)
        round_label = "" if pd.isna(raw_round) else str(raw_round).strip()
        # A knockout tie is filed under a stage name, not a number.
        if round_label.replace(".0", "").isdigit():
            round_label = str(int(float(round_label)))
        season = str(getattr(record, "Season", None) or config.season)
        rows.append({
            "fixture_id": make_fixture_id(
                config.code, season, round_label or "0", date,
                str(record.Home), str(record.Away),
            ),
            "match_date": date.strftime("%Y-%m-%d"),
            "season": season,
            "round": round_label or None,
            "home_team": str(record.Home),
            "away_team": str(record.Away),
            "home_goals": int(home_goals) if played else None,
            "away_goals": int(away_goals) if played else None,
            "result": (
                "H" if played and home_goals > away_goals
                else "A" if played and home_goals < away_goals
                else "D" if played else None
            ),
            "status": "played" if played else "scheduled",
        })
    payload = _envelope(config, generated_at, "results", rows)
    contract.validate_results(payload)
    return payload


def meta_payload(league: str, config: LeagueConfig, generated_at: datetime) -> dict:
    """How stale each part of this league's data is.

    The gap this closes: a consumer could see a signal but not tell whether the
    model behind it was fitted last night or three weeks ago. Each stage carries
    its own timestamp because they go stale independently, and collapsing them
    into one "updated_at" is what made that invisible: the capture loop
    republishes several times an hour, so a single timestamp always looks fresh
    however old the model is.
    """
    lp = paths.for_league(league)
    matches = pd.read_csv(lp.matches_csv)
    matches["MatchDate"] = parse_date_only_series(matches["Date"])
    played = matches[pd.to_numeric(matches["HG"], errors="coerce").notna()]

    def stamp(path: str, key: str) -> str | None:
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle).get(key)
        except (OSError, ValueError):
            return None

    upcoming = load_upcoming(lp.upcoming_fixtures_csv)
    return {
        "schema": contract.SCHEMA_VERSION,
        "league": config.id,
        "generated_at": contract.utc(generated_at),
        "competition": {
            "code": config.code, "name": config.name,
            "season": config.season, "total_rounds": config.total_rounds,
            "timezone": config.timezone,
        },
        "model": {
            "name": config.model_name, "version": config.model_version,
            # Deliberately not touched by an odds-only republish, so it keeps
            # pointing at the last real fit.
            "updated_at": stamp(lp.model_meta_json, "model_updated_at"),
        },
        "data": {
            "fixtures_updated_at": stamp(lp.fixtures_meta_json, "fixtures_updated_at"),
            "matches_played": int(len(played)),
            "last_completed_match": (
                played["MatchDate"].max().strftime("%Y-%m-%d") if len(played) else None
            ),
            "next_fixture": (
                contract.utc(min(f.kickoff for f in upcoming)) if upcoming else None
            ),
            "xg_coverage": int(pd.to_numeric(matches["HxG"], errors="coerce").notna().sum()),
        },
        # Where each upcoming fixture stands with each polled book: opened, still
        # unpriced and when last asked, or not yet inside its window. For the
        # board's Fetch button, which is worth pressing only while a book still
        # owes an open. Display only: nothing that decides a signal reads it.
        "capture": {"fixtures": capture_status.capture_status(
            league, config, now=generated_at)},
    }


# --------------------------------------------------------------------------- #
# the manifest
# --------------------------------------------------------------------------- #

def index_payload(configs: dict[str, LeagueConfig], generated_at: datetime) -> dict:
    """The one address a consumer hardcodes.

    Carries the signal threshold and the validation state per league, so a board
    stops holding its own copy of either. Both had already drifted: one board
    hardcoded a threshold three times smaller than the producer's.

    A league with ``publish.published: false`` is left out. The manifest is not
    only read by boards: the capture timer discovers which leagues to dispatch
    captures for from this list, so naming a league here enlists it in production
    whether or not anything downstream displays it.
    """
    configs = {k: c for k, c in configs.items() if c.publish.published}
    payload = {
        "schema": contract.SCHEMA_VERSION,
        "generated_at": contract.utc(generated_at),
        "leagues": [
            {
                "id": config.id,
                "name": config.name,
                "code": config.code,
                "season": config.season,
                "timezone": config.timezone,
                "validated": config.publish.validated,
                "caveat": config.publish.caveat or None,
                "ev_min": config.signals.ev_min,
                "allow_draw": config.signals.allow_draw,
                "updated_at": contract.utc(generated_at),
                "files": {name: f"{config.id}/{name}.json" for name in contract.LEAGUE_FILES},
            }
            for config in configs.values()
        ],
    }
    contract.validate_index(payload)
    return payload


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def publish_league(
    league: str,
    config: LeagueConfig,
    signals: list[Signal],
    *,
    generated_at: datetime | None = None,
) -> dict[str, str]:
    """Write one league's canonical files. Returns what it wrote.

    Writes nothing for a league the manifest does not name, so the public tree
    never holds files no consumer can discover.
    """
    if not config.publish.published:
        log.info("%s: not published, writing nothing", league)
        return {}
    generated_at = generated_at or datetime.now(timezone.utc)
    lp = paths.for_league(league)
    lp.ensure_dirs()

    written: dict[str, str] = {}
    for name, payload in (
        ("signals", signals_payload(config, signals, generated_at)),
        ("results", results_payload(league, config, generated_at)),
        ("meta", meta_payload(league, config, generated_at)),
    ):
        path = lp.public_json(name)
        _write(path, payload)
        written[name] = path
    log.info("%s: published %s", league, ", ".join(sorted(written)))
    return written


def publish_index(*, generated_at: datetime | None = None) -> str:
    generated_at = generated_at or datetime.now(timezone.utc)
    path = paths.public_index_json()
    _write(path, index_payload(load_all(), generated_at))
    return path
