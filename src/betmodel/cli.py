"""One entry point for every league and every stage.

    betmodel leagues
    betmodel csl model
    betmodel ligamx capture-opens --dry-run
    betmodel all publish

Replaces a shell script per repository, each with its own verbs. The league list
is discovered from ``leagues/``, so a new league gets every command without this
file changing, which is the whole point of the merge.

``all`` as the league runs a stage for every league. A stage that fails for one
league does not stop the others: the leagues are independent, and a Liga MX
outage must not cost a Chinese Super League capture.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timezone

from betmodel.config import ConfigError, available_leagues, load_league

log = logging.getLogger("betmodel")

ALL = "all"


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #

def _fixtures(league: str, args) -> int:
    from betmodel.fixtures.sync import sync

    stats = sync(
        league, load_league(league), dry_run=args.dry_run,
        allow_empty_upcoming=args.allow_empty_upcoming,
    )
    log.info("%s: fixtures %s", league, stats)
    return 0


def _discover(league: str, args) -> int:
    from betmodel.fixtures.discover import discover

    stats = discover(league, load_league(league), dry_run=args.dry_run,
                     ignore_schedule=args.ignore_schedule)
    log.info("%s: discover %s", league, stats)
    # Named to the workflow so the opening-lines step of this same tick asks every
    # book about the new fixtures at once (D46). A dry run wrote nothing.
    if stats.get("added") and not args.dry_run:
        getattr(args, "discovered", []).append(league)
    return 0


def _xg(league: str, args) -> int:
    from betmodel.xg import auxiliary_sync
    from betmodel.xg.sync import sync

    config = load_league(league)
    stats = sync(league, config, dry_run=args.dry_run, limit=args.limit)
    log.info("%s: xg %s", league, stats)
    # After the primary has written, and unable to undo it: an auxiliary sync
    # logs its own failure and returns (D42).
    for source in config.model.enabled_auxiliary:
        if source.source is None or source.source.provider != "sofascore":
            continue
        auxiliary_sync.sync(league, config, source, dry_run=args.dry_run, limit=args.limit)
    return 0


def _freshness(league: str, args) -> int:
    from betmodel.xg.freshness import check

    reading = check(league, load_league(league), dry_run=args.dry_run)
    return 0


def _model(league: str, args) -> int:
    from betmodel.models.run import run_model

    fit = run_model(league, write=not args.dry_run)
    log.info("%s: fitted %d matches over %d teams", league, fit.n_matches, len(fit.teams))
    return 0


def _capture_opens(league: str, args) -> int:
    from betmodel.odds.capture_open import (
        PROVIDER_ORDER, TRIGGER_MANUAL, TRIGGER_SCHEDULE, capture_opens,
    )

    # The board's Fetch button names one league. Only that league skips its
    # pacing; every other league in the same tick keeps its own schedule.
    forced = getattr(args, "ignore_schedule_for", None) == league
    # A fixture discovery just added to this league's schedule. The books are asked
    # now rather than at their next interval, because the only proof an opener can
    # have is a sighting of the fixture unpriced, and a knockout pairing is often
    # priced within the hour (D46). Still a scheduled capture, not a manual one.
    newly_listed = league in (getattr(args, "new_fixtures_in", None) or ())
    if newly_listed and not forced:
        log.info("%s: new fixtures on the schedule; asking every book now", league)
    stats = capture_opens(
        league, load_league(league), dry_run=args.dry_run,
        providers=tuple(args.providers) if args.providers else PROVIDER_ORDER,
        ignore_schedule=args.ignore_schedule or forced or newly_listed,
        trigger=TRIGGER_MANUAL if forced else TRIGGER_SCHEDULE,
    )
    log.info("%s: opens %s", league, stats)
    from betmodel.odds.requote import requote

    # After the capture has been written, so nothing it does can cost an opener.
    config = load_league(league)
    try:
        log.info("%s: requote %s", league, requote(league, config, dry_run=args.dry_run))
    except Exception:
        # A record nobody bets on must never redden the tick that captures openers.
        if not config.odds.open.record_after_anchor:
            raise
        log.exception("%s: the record-only re-check failed; the capture is unaffected", league)
    return 0


def _capture_shadow(league: str, args) -> int:
    """Watch Pinnacle through PinnAPI beside the real capture; writes only its own file (D48)."""
    from betmodel.odds import pinnacle_shadow

    # Asked off its interval whenever the tick had a reason to ask the books:
    # a manual run, a board Fetch, a discovery, or a price that just landed.
    force = (args.ignore_schedule
             or getattr(args, "ignore_schedule_for", None) == league
             or league in (getattr(args, "new_fixtures_in", None) or ()))
    pinnacle_shadow.watch(league, load_league(league), force=force, dry_run=args.dry_run)
    return 0


def _capture_anchor(league: str, args) -> int:
    """Fetch the anchor for any edge that cleared the bar without one.

    Run after a capture that appended, before publish: it is what keeps the
    anchor gate from stranding a real signal for the length of the anchor's own
    poll interval.
    """
    from betmodel.signals.anchor_rescue import rescue

    stats = rescue(league, load_league(league), dry_run=args.dry_run)
    log.info("%s: anchor rescue %s", league, stats)
    return 0


def _capture_closes(league: str, args) -> int:
    from betmodel.odds.capture_close import capture_closes

    stats = capture_closes(league, load_league(league), dry_run=args.dry_run)
    log.info("%s: closes %s", league, stats)
    return 0


def _reduce(league: str, args) -> int:
    from betmodel.odds import reduce as reduce_module

    config = load_league(league)
    records = reduce_module.build_records(league, config)
    stats = reduce_module.merge(
        league, records, dry_run=args.dry_run, create_columns=args.create_columns
    )
    log.info("%s: reduce %s", league, stats)
    missing = reduce_module.missing_columns(league, records)
    if missing:
        log.warning("%s: captured data with nowhere to go: %s", league, missing)
    return 0


def _signals(league: str, args) -> int:
    from betmodel.publish import public
    from betmodel.signals.engine import build_signals

    config = load_league(league)
    signals = build_signals(league, config)
    firing = [s for s in signals if s.fires]
    log.info("%s: %d priced fixtures, %d firing", league, len(signals), len(firing))
    if args.dry_run:
        for signal in firing:
            log.info("  %s %s @ %.2f (ev %+.3f)", signal.fixture_id, signal.pick,
                     signal.best[signal.pick].odds, signal.ev or 0.0)
        return 0
    public.publish_league(league, config, signals, generated_at=_now())
    return 0


def _notify(league: str, args) -> int:
    from betmodel.notify.telegram import notify

    sent = notify(league, load_league(league), dry_run=args.dry_run)
    log.info("%s: %d alert(s)", league, sent)
    return 0


def _close_report(league: str, args) -> int:
    from betmodel.notify.close_report import report

    report(league, load_league(league), dry_run=args.dry_run)
    return 0


def _publish(league: str, args) -> int:
    for stage in (_signals,):
        stage(league, args)
    return 0


def _all(league: str, args) -> int:
    """The full local chain, in dependency order."""
    for stage in (_fixtures, _xg, _freshness, _reduce, _model,
                  _signals, _notify):
        stage(league, args)
    return 0


#: League-scoped stages.
STAGES = {
    "fixtures": _fixtures,
    "discover": _discover,
    "xg": _xg,
    "freshness": _freshness,
    "model": _model,
    "capture-opens": _capture_opens,
    "capture-anchor": _capture_anchor,
    "capture-shadow": _capture_shadow,
    "capture-closes": _capture_closes,
    "reduce": _reduce,
    "signals": _signals,
    "notify": _notify,
    "close-report": _close_report,
    "publish": _publish,
    "all": _all,
}

NOT_YET: dict[str, str] = {}


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="betmodel", description=__doc__)
    parser.add_argument("league", help=f"a league id, or {ALL!r}")
    parser.add_argument("stage", nargs="?", help=", ".join(sorted(STAGES)))
    parser.add_argument("--dry-run", action="store_true",
                        help="decide and report, write nothing and spend no quota")
    parser.add_argument("--providers", nargs="*",
                        help="restrict a capture to these providers")
    parser.add_argument("--create-columns", action="store_true",
                        help="let reduce add a missing column to the match table")
    parser.add_argument("--allow-empty-upcoming", action="store_true",
                        help="accept a provider returning no upcoming fixture "
                             "(season end); refused by default")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap how many per-match fetches one xG run makes")
    parser.add_argument("--ignore-schedule", action="store_true",
                        help="poll every book now, whatever its poll interval; "
                             "for a manual run, which is reached for when "
                             "something is already wrong")
    parser.add_argument("--ignore-schedule-for", metavar="LEAGUE", default=None,
                        help="as --ignore-schedule, for this one league only, and "
                             "mark what it captures as a manual fetch; how the "
                             "board's Fetch button reaches capture-opens")
    parser.add_argument("--new-fixtures-in", metavar="LEAGUES", default="",
                        help="comma-separated leagues whose schedule just gained a "
                             "fixture; capture-opens asks every book in them now")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )

    if args.league == "leagues":
        for league in available_leagues():
            config = load_league(league)
            print(f"{config.id:10s} {config.name:24s} {config.season:15s} "
                  f"ev_min={config.signals.ev_min}")
        return 0

    if args.league == "index":
        from betmodel.publish import public

        print(public.publish_index(generated_at=_now()))
        return 0

    if not args.stage:
        print("a stage is required; one of: " + ", ".join(sorted(STAGES)), file=sys.stderr)
        return 2
    if args.stage in NOT_YET:
        print(f"{args.stage}: {NOT_YET[args.stage]}", file=sys.stderr)
        return 2
    if args.stage not in STAGES:
        print(f"unknown stage {args.stage!r}; one of: " + ", ".join(sorted(STAGES)),
              file=sys.stderr)
        return 2

    args.discovered = []
    args.new_fixtures_in = [s.strip() for s in args.new_fixtures_in.split(",") if s.strip()]
    unknown = [s for s in args.new_fixtures_in if s not in available_leagues()]
    if unknown:
        print(f"unknown league(s) {unknown} for --new-fixtures-in; "
              f"have: {', '.join(available_leagues())}", file=sys.stderr)
        return 2

    if args.ignore_schedule_for and args.ignore_schedule_for not in available_leagues():
        print(f"unknown league {args.ignore_schedule_for!r} for --ignore-schedule-for; "
              f"have: {', '.join(available_leagues())}", file=sys.stderr)
        return 2

    leagues = list(available_leagues()) if args.league == ALL else [args.league]
    for league in leagues:
        if league not in available_leagues():
            print(f"unknown league {league!r}; have: {', '.join(available_leagues())}",
                  file=sys.stderr)
            return 2

    failed: list[str] = []
    for league in leagues:
        try:
            STAGES[args.stage](league, args)
        except (ConfigError, Exception) as exc:  # noqa: BLE001
            # One league's outage must not cost another league's capture, and a
            # capture missed is not recoverable.
            failed.append(league)
            log.error("%s %s failed: %s", league, args.stage, exc)
            if len(leagues) == 1:
                _report_failed(failed)
                raise
    _report_failed(failed)
    _report_discovered(args.discovered)
    return 1 if failed else 0


def _report_discovered(leagues: list[str]) -> None:
    """Name the leagues discovery just added fixtures to, for the opens step.

    One line for the whole run, because under ``all`` a line per league would
    leave only the last one: a step output keeps the final value of a name.
    """
    path = os.environ.get("GITHUB_OUTPUT")
    if not path or not leagues:
        return
    try:
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"discovered={','.join(leagues)}\n")
    except OSError as exc:
        log.warning("could not record the discovered leagues: %s", exc)


def _report_failed(failed: list[str]) -> None:
    """Name the failed leagues to the workflow, for its failure alert.

    The refresh runs ``all``, so without this the alert could say only that
    some league failed; on 2026-11-23 it read "all leagues" for a Liga MX-only
    fault. A step output, because the alert is sent by curl in a later step that
    must not depend on this package importing. Nothing outside Actions.
    """
    path = os.environ.get("GITHUB_OUTPUT")
    if not path or not failed:
        return
    names = []
    for league in failed:
        try:
            names.append(load_league(league).name)
        except Exception:  # noqa: BLE001 -- a broken config is a failure to name, not hide
            names.append(league)
    try:
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"failed_leagues={'、'.join(names)}\n")
    except OSError as exc:
        log.warning("could not record the failed leagues for the alert: %s", exc)


if __name__ == "__main__":
    raise SystemExit(main())
