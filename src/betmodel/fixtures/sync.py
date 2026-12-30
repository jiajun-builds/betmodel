"""Refresh the match history and the upcoming-fixture list.

Provider-agnostic: which upstream a league uses is configuration, and the two
shipped leagues use different ones because only one of them has a schedule source
that a cloud runner can reach.

Three rules, each protecting against a way this stage can destroy data rather
than merely fail.

**Never erase.** A played match already in the history is updated in place, never
removed. An upstream that briefly forgets a season would otherwise delete years of
results, and a model refit immediately afterwards would train on the remains.

**Never blank the schedule.** An empty upcoming list is refused unless explicitly
allowed. Every timing decision downstream reads that file, so an outage that
emptied it would silently stop opening-line capture rather than raise.

The one empty list that is accepted without being told is the end of a season,
and only on evidence the response itself carries: every match in it is final,
and every fixture the stored list was waiting for is in the past and now among
them. An outage cannot produce that -- it would have to return the very results
the stored list was waiting on while losing everything after them. Before this,
the CSL's last round (2026-11-08) left every daily refresh failing, and a stage
that fails every day for four months is one whose real failures nobody reads.

**Forward-only.** Results are merged for matches the upstream now reports as
played; a match that reverts to unplayed is left as it is.

**Only a final score is a result.** Because a stored result is never revisited,
a score taken while the match is still being played stays wrong forever. Both
providers carry a score from kickoff, so a score alone is not evidence the match
is over: the provider's own status has to say so, and where it says nothing
usable the kickoff has to be comfortably in the past. Seven CSL rows were written
between 6 and 70 minutes after kickoff before this rule existed.

A match is **not** keyed on its stored date, because that date cannot be trusted
to mean anything in particular. Classified against provider truth, one league's
history carries at least three timezone conventions: league-local for one season,
UK-local for the stretch backfilled from a public archive that stamps in UK time,
and UTC for a handful. Keying on it reported 98 additions where the answer was
none, and writing them would have duplicated a third of a season.

So the key is the team pairing within a small date tolerance. A pairing does not
recur within days, which makes it unambiguous where the date is not, and the
matched row then gets an explicit ``kickoff_utc`` written into it so the
ambiguity stops propagating.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from betmodel import paths, teams
from betmodel.config.schema import LeagueConfig, SourceConfig
from betmodel.dates import parse_date_only_series, stamp

log = logging.getLogger(__name__)

#: Columns a fixture row contributes to the match history.
MATCH_COLUMNS = [
    "Country", "League", "Season", "Round", "Date", "Time",
    "Home", "Away", "HG", "AG", "Res",
]

#: The unambiguous kickoff, written into the match history as it is learned.
#: The Date and Time columns predate it and are left alone: they are what several
#: seasons of research already reference, and rewriting them would silently move
#: rows other work is keyed to.
KICKOFF_COLUMN = "kickoff_utc"

#: How far the stored date may sit from the true matchday and still be the same
#: match. Two days covers every timezone convention found in the histories, and a
#: pairing does not recur within two days.
DATE_TOLERANCE_DAYS = 2

#: Columns the fitted target and the odds reducer expect to find.
DERIVED_COLUMNS = ["HxG", "AxG", "HExpG+", "AExpG+"]

#: How long after kickoff a score is taken as final when the provider gives no
#: usable status. Ninety minutes, half-time and stoppage come to about two hours;
#: the margin costs nothing, since a result written a day later is just as good.
RESULT_SETTLE = timedelta(hours=3)

#: Provider statuses, lower-cased. A status in neither set is unknown and falls
#: back to RESULT_SETTLE rather than blocking results: guessing "not finished"
#: for a spelling nobody listed would stop every result being recorded, silently.
FINISHED_STATUSES = frozenset({
    # TheSportsDB
    "match finished", "ft", "aet", "pen", "after extra time", "after penalties",
    # SofaScore status.type
    "finished",
})
UNFINISHED_STATUSES = frozenset({
    # TheSportsDB
    "not started", "ns", "tbd", "1h", "ht", "2h", "et", "bt", "p", "live",
    "in progress", "break time", "susp", "int", "pst", "postponed", "canc",
    "cancelled", "abd", "abandoned",
    # SofaScore status.type
    "notstarted", "inprogress", "interrupted", "delayed", "willcontinue", "canceled",
})


def status_finished(status) -> bool | None:
    """The provider's word on whether a match is over: True, False, or None if it
    gave no status this module knows how to read."""
    text = str(status or "").strip().lower()
    if text in FINISHED_STATUSES:
        return True
    if text in UNFINISHED_STATUSES:
        return False
    if text:
        log.debug("unrecognised match status %r; falling back to kickoff age", status)
    return None


def empty_history(config: LeagueConfig) -> pd.DataFrame:
    """The match table a league starts life with.

    A new league has no history, and every stage downstream reads this file, so
    without it adding a league means hand-building a CSV with exactly the right
    columns. The odds columns are derived from the league's own book list, which
    is the same source the reducer uses, so the two cannot disagree.
    """
    from betmodel.odds.reduce import schema_prefixes

    columns = list(MATCH_COLUMNS) + DERIVED_COLUMNS + [KICKOFF_COLUMN]
    for prefix in dict.fromkeys(schema_prefixes(config).values()):
        for phase in ("open", "close"):
            columns += [f"{prefix}_{phase}_{side}" for side in ("h", "d", "a")]
    return pd.DataFrame(columns=columns)

UPCOMING_COLUMNS = ["Season", "Round", "Date", "Time", "Home", "Away", "kickoff_utc"]


@dataclass(frozen=True)
class Match:
    """One match as every provider must present it."""

    season: str
    round: str
    kickoff: datetime
    home: str
    away: str
    home_goals: int | None = None
    away_goals: int | None = None
    #: The provider's status, read through `status_finished`.
    finished: bool | None = None

    def local_date(self, timezone_name: str) -> str:
        """The matchday as the league experiences it, which is how it is stored."""
        return self.kickoff.astimezone(ZoneInfo(timezone_name)).strftime("%Y-%m-%d")

    @property
    def played(self) -> bool:
        """A score exists. Not the same as a result: see `final`."""
        return self.home_goals is not None and self.away_goals is not None

    def final(self, now: datetime) -> bool:
        """The score is the result and may be written to the history."""
        if not self.played or self.finished is False:
            return False
        return self.finished is True or self.kickoff + RESULT_SETTLE <= now

    @property
    def result(self) -> str | None:
        if not self.played:
            return None
        if self.home_goals > self.away_goals:
            return "H"
        return "A" if self.home_goals < self.away_goals else "D"


# --------------------------------------------------------------------------- #
# providers
# --------------------------------------------------------------------------- #

def _from_thesportsdb(config: LeagueConfig, source: SourceConfig) -> list[Match]:
    from betmodel.providers.thesportsdb import TheSportsDBClient

    client = TheSportsDBClient(
        league_id=str(source.require("league_id")),
        max_rounds=int(source.get("max_rounds", 35)),
    )
    mapping = teams.for_league(config.id)
    matches: list[Match] = []
    for label, candidates in source.require("seasons"):
        spelling = client.resolve_season(list(candidates))
        if spelling is None:
            log.warning("no season spelling answered for %s; skipping", label)
            continue
        for event in client.season_events(spelling):
            kickoff = _parse_kickoff(event.get("dateEvent"), event.get("strTime"))
            raw_home = str(event.get("strHomeTeam") or "")
            raw_away = str(event.get("strAwayTeam") or "")
            home = mapping.to_standard(raw_home)
            away = mapping.to_standard(raw_away)
            _report_unmapped(config, "TheSportsDB events", (raw_home, home), (raw_away, away))
            if kickoff is None or not home or not away:
                continue
            matches.append(Match(
                season=str(label), round=str(event.get("intRound") or ""),
                kickoff=kickoff, home=home, away=away,
                home_goals=_int(event.get("intHomeScore")),
                away_goals=_int(event.get("intAwayScore")),
                finished=status_finished(event.get("strStatus")),
            ))
    return matches


def _report_unmapped(config: LeagueConfig, source: str, *pairs) -> None:
    """Name each club the mapping could not place. The match is still dropped:
    a club this stage cannot name never reaches the history or the upcoming
    list, which looks exactly like a fixture the provider has not published."""
    for raw, standard in pairs:
        if raw and standard is None:
            teams.report_unmapped(config.id, source, raw)


def season_label(event: dict, listed_under: str, labels, kickoff: datetime,
                 timezone_name: str) -> str:
    """"Clausura 2027": the tournament the event names, and its local year.

    **From the event, not from the season it is listed under.** SofaScore filed
    the whole 2026-27 year as one season called "Liga MX, Apertura 2026" (id
    96191), Clausura included, and labelling by the season put 153 Clausura 2027
    fixtures on the list as Apertura 2026, round 1 beside a round 1 already
    played. The event's own ``tournament.name`` still says which half it is.

    The year is the one it is played in, because that is what the history holds;
    SofaScore's spelling of it has been "25/26" and "2026" for the same column.
    """
    name = str((event.get("tournament") or {}).get("name") or "").casefold()
    phase = next((l for l in labels if str(l).casefold() in name), listed_under)
    return f"{str(phase).title()} {kickoff.astimezone(ZoneInfo(timezone_name)).year}"


def _from_sofascore(config: LeagueConfig, source: SourceConfig,
                    kinds: tuple[str, ...] = ("last", "next")) -> list[Match]:
    from betmodel.providers.sofascore import (
        SofascoreClient, event_goals, round_label,
    )

    client = SofascoreClient(
        xg_strategy=source.get("period_strategy", "halves_sum")
    )
    mapping = teams.for_league(config.id)
    matches: list[Match] = []
    for label, tournament in (source.require("tournaments") or {}).items():
        seasons = client.seasons(int(tournament))
        if not seasons:
            log.warning("no seasons for tournament %s", tournament)
            continue
        season_id = seasons[0]["id"]
        labels = tuple(source.require("tournaments"))
        for kind in kinds:
            for event in client.season_events(int(tournament), season_id, kind):
                kickoff = _from_timestamp(event.get("startTimestamp"))
                raw_home = str((event.get("homeTeam") or {}).get("name") or "")
                raw_away = str((event.get("awayTeam") or {}).get("name") or "")
                home = mapping.to_standard(raw_home)
                away = mapping.to_standard(raw_away)
                _report_unmapped(config, "SofaScore events",
                                 (raw_home, home), (raw_away, away))
                if kickoff is None or not home or not away:
                    continue
                home_goals, away_goals = event_goals(event)
                matches.append(Match(
                    season=season_label(event, str(label), labels, kickoff,
                                        config.timezone),
                    round=round_label(event),
                    kickoff=kickoff, home=home, away=away,
                    home_goals=home_goals, away_goals=away_goals,
                    finished=status_finished((event.get("status") or {}).get("type")),
                ))
    return matches


PROVIDERS = {"thesportsdb": _from_thesportsdb, "sofascore": _from_sofascore}


def fetch(config: LeagueConfig) -> list[Match]:
    source = config.sources["fixtures"]
    if source.provider not in PROVIDERS:
        raise ValueError(
            f"{config.id}: no fixture provider named {source.provider!r}; "
            f"have {sorted(PROVIDERS)}"
        )
    return PROVIDERS[source.provider](config, source)


# --------------------------------------------------------------------------- #
# merge
# --------------------------------------------------------------------------- #

def sync(
    league: str,
    config: LeagueConfig,
    *,
    dry_run: bool = False,
    allow_empty_upcoming: bool = False,
    now: datetime | None = None,
) -> dict[str, int]:
    """Fetch, merge into the history, and rewrite the upcoming list."""
    now = now or datetime.now(timezone.utc)
    lp = paths.for_league(league)
    matches = fetch(config)
    stats = {"fetched": len(matches), "updated": 0, "added": 0, "upcoming": 0}
    if not matches:
        log.warning("%s: the fixture provider returned nothing; leaving files alone", league)
        return stats

    if os.path.exists(lp.matches_csv):
        history = pd.read_csv(lp.matches_csv)
        history["MatchDate"] = parse_date_only_series(history["Date"])
    else:
        log.info("%s: no match table yet, starting one", league)
        history = empty_history(config)
        history["MatchDate"] = pd.Series(dtype="datetime64[ns]")
    if KICKOFF_COLUMN not in history.columns:
        history[KICKOFF_COLUMN] = pd.NA
    stats["stamped"] = 0
    stats["not_final"] = 0
    stats["disagrees"] = 0

    by_pairing: dict[tuple[str, str], list[int]] = {}
    for position, row in history.iterrows():
        by_pairing.setdefault((str(row.Home), str(row.Away)), []).append(position)
    tolerance = pd.Timedelta(days=DATE_TOLERANCE_DAYS)

    for match in matches:
        if not match.played:
            continue
        if not match.final(now):
            # Left for a later run: a stored result is never revisited, so a
            # score written now would be the live one for good.
            stats["not_final"] += 1
            log.info("%s: %s v %s (kickoff %s) has a score but is not final; "
                     "not recorded yet", league, match.home, match.away, _iso(match.kickoff))
            continue
        position = _locate(history, by_pairing, match, config.timezone, tolerance)
        if position is None:
            stats["added"] += 1
            history.loc[len(history)] = _row(config, match, history.columns)
            continue
        # Record the unambiguous kickoff on the row we just identified, so the
        # next run does not have to infer it again.
        if pd.isna(history.at[position, KICKOFF_COLUMN]):
            history.at[position, KICKOFF_COLUMN] = _iso(match.kickoff)
            stats["stamped"] += 1
        # Update in place. Never remove, and never revert a played match.
        if pd.isna(history.at[position, "HG"]):
            history.at[position, "HG"] = match.home_goals
            history.at[position, "AG"] = match.away_goals
            history.at[position, "Res"] = match.result
            stats["updated"] += 1
        elif (history.at[position, "HG"], history.at[position, "AG"], history.at[position, "Res"]) != (
                match.home_goals, match.away_goals, match.result):
            # Reported, not corrected: an awarded score or a provider's slip would
            # overwrite a good result. Eight live scores sat here unseen for months (D65).
            stats["disagrees"] += 1
            log.warning("%s: %s v %s on %s is stored as %s-%s (%s) and the provider says %s-%s; "
                        "check it by hand", league, match.home, match.away,
                        history.at[position, "Date"], history.at[position, "HG"],
                        history.at[position, "AG"], history.at[position, "Res"],
                        match.home_goals, match.away_goals)

    upcoming = sorted(
        (m for m in matches if not m.played and m.kickoff > now),
        key=lambda m: m.kickoff,
    )
    stats["upcoming"] = len(upcoming)
    complete, why = (False, "")
    if not upcoming and not allow_empty_upcoming:
        complete, why = season_complete(
            matches, lp.upcoming_fixtures_csv, now, tolerance)
        if complete:
            stats["season_complete"] = 1
    refuse_upcoming = not upcoming and not allow_empty_upcoming and not complete

    if dry_run:
        log.info("%s: would write %s", league, stats)
        if refuse_upcoming:
            log.warning("%s: no upcoming fixture (%s); would keep the existing list",
                        league, why)
        elif complete:
            log.info("%s: season complete; would write an empty upcoming list", league)
        return stats

    # The results first, unconditionally. The guard below protects the upcoming
    # list, not the history: at the end of a season the last round's results
    # arrive in the same response that has no fixture left in it, and refusing
    # the whole write threw them away on every run until someone noticed.
    lp.ensure_dirs()
    history.drop(columns=["MatchDate"]).to_csv(lp.matches_csv, index=False)
    if refuse_upcoming:
        raise RuntimeError(
            f"{league}: the provider returned no upcoming fixture, and this does "
            f"not look like the end of a season: {why}. Results were written; "
            "the upcoming list was not, because every timing decision downstream "
            "reads it and it is not overwritten with nothing. Pass "
            "allow_empty_upcoming to override."
        )
    if complete:
        log.info("%s: season complete; every fixture on the list has been played, "
                 "so the upcoming list is now empty", league)
    pd.DataFrame([upcoming_row(m, config) for m in upcoming],
                 columns=UPCOMING_COLUMNS).to_csv(
        lp.upcoming_fixtures_csv, index=False
    )
    _stamp(lp.fixtures_meta_json, now)
    log.info("%s: fixtures %s", league, stats)
    return stats


def upcoming_row(match: Match, config: LeagueConfig) -> dict[str, str]:
    """One row of the upcoming list. Shared with `discover`, which appends to it."""
    return {
        "Season": match.season, "Round": match.round,
        "Date": match.local_date(config.timezone),
        "Time": match.kickoff.strftime("%H:%M"),
        "Home": match.home, "Away": match.away,
        "kickoff_utc": stamp(match.kickoff),
    }


def season_complete(matches: list[Match], stored_path: str, now: datetime,
                    tolerance) -> tuple[bool, str]:
    """Whether an empty schedule is the end of a season rather than an outage.

    ``(True, "")``, or ``(False, why not)``. Both conditions must hold, because
    each alone is what a partial response could look like:

    * every match the provider returned is final, so nothing is in play,
      postponed without a new date, or still to come; and
    * the stored upcoming list says what the schedule was waiting for, and every
      fixture on it has kicked off and is among those final matches.

    A stored list that cannot be read is no evidence, so it refuses. One that is
    readable and empty is this decision having been made on an earlier run.

    A postponed original that has been replayed is not unfinished. SofaScore
    keeps the abandoned listing (no score, the old date) beside the replacement,
    and Liga MX's six of them held the guard shut for good: it refused the
    Apertura's last round on 2026-11-23 and would have refused every day of the
    winter break. See `_superseded`.
    """
    unfinished = [m for m in matches
                  if not (m.played and m.final(now)) and not _superseded(m, matches, now)]
    if unfinished:
        shown = ", ".join(f"{m.home} v {m.away} ({_iso(m.kickoff)})" for m in unfinished[:5])
        return False, f"{len(unfinished)} match(es) not final: {shown}"

    from betmodel.fixtures.upcoming import load_upcoming

    try:
        stored = load_upcoming(stored_path)
    except (OSError, ValueError) as exc:
        return False, f"no readable stored upcoming list to check against ({exc})"

    finals: dict[tuple[str, str], list[datetime]] = {}
    for m in matches:
        finals.setdefault((m.home, m.away), []).append(m.kickoff)
    missing = [
        f for f in stored
        if f.kickoff > now
        or not any(abs(k - f.kickoff) <= tolerance for k in finals.get(f.key, ()))
    ]
    if missing:
        shown = ", ".join(f"{f.label} ({_iso(f.kickoff)})" for f in missing[:5])
        return False, (f"{len(missing)} fixture(s) on the stored list are not among "
                       f"the finished matches: {shown}")
    return True, ""


def _superseded(match: Match, matches: list[Match], now: datetime) -> bool:
    """An unplayed past listing whose pairing was later played to a result.

    Same season, so a Clausura meeting never stands in for a postponed Apertura
    one. Unplayed only: a score that is not yet final is a match in progress,
    and a postponement with no replayed match yet is still owed.
    """
    if match.played or match.kickoff > now:
        return False
    return any(
        other.season == match.season and other.home == match.home
        and other.away == match.away and other.kickoff > match.kickoff
        and other.final(now)
        for other in matches
    )


def _locate(history, by_pairing, match: Match, zone: str, tolerance) -> int | None:
    """The history row for this match, or None.

    Nearest date wins among the candidates for a pairing, which resolves the one
    case a pairing can repeat inside the tolerance: a two-legged tie.
    """
    candidates = by_pairing.get((match.home, match.away))
    if not candidates:
        return None
    target = pd.Timestamp(match.local_date(zone))
    best, best_gap = None, None
    for position in candidates:
        gap = abs(history.at[position, "MatchDate"] - target)
        if gap <= tolerance and (best_gap is None or gap < best_gap):
            best, best_gap = position, gap
    return best


def _iso(moment: datetime) -> str:
    return stamp(moment)


def _row(config: LeagueConfig, match: Match, columns) -> list:
    values = {
        "Country": config.name, "League": config.name, "Season": match.season,
        "Round": match.round, "Date": match.local_date(config.timezone),
        "Time": match.kickoff.strftime("%H:%M"), "Home": match.home, "Away": match.away,
        "HG": match.home_goals, "AG": match.away_goals, "Res": match.result,
        "MatchDate": pd.Timestamp(match.local_date(config.timezone)),
        KICKOFF_COLUMN: _iso(match.kickoff),
    }
    return [values.get(column) for column in columns]


def _stamp(path: str, moment: datetime) -> None:
    import json

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"fixtures_updated_at": moment.isoformat(timespec="seconds")}, handle)


def _int(value) -> int | None:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _parse_kickoff(date_value, time_value) -> datetime | None:
    if not date_value:
        return None
    stamp = pd.to_datetime(f"{date_value} {time_value or '00:00'}", utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp.to_pydatetime()


def _from_timestamp(value) -> datetime | None:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc)
    except (TypeError, ValueError):
        return None
