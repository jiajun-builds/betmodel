"""When a (fixture, book) was first seen WITHOUT a price.

This file stores evidence, not odds, and it answers the one question the odds
history cannot: is a captured price actually an *opening* price?

The original test was ``(kickoff - lookahead) >= first capture we ever made``,
which asks whether the book could have priced the fixture before we started
watching. Sound, but conservative in a way that costs real data: it rejects a
fixture that entered the lookahead before capture began even when we can see,
right now, that no book has priced it yet. Measured on one round, that was all
nine fixtures, both books unpriced, every one destined to produce a genuine
opening line.

The fix is to record the observation instead of reasoning about what might have
happened. If we saw (fixture, book) unpriced at time T, any price captured after
T is by definition the first that book posted. That is a proof, not a proxy.

Both tests are kept and either suffices. The old one still covers fixtures that
entered the lookahead after capture began, where we may never happen to catch an
unpriced tick because the book was already quoting.

It has to be written as it happens. An unpriced fixture leaves no trace anywhere
else, by construction there is no odds row for it, and the window to observe it
shuts the moment the book posts. Nothing reconstructs this after the fact, which
is why it is recorded inline and tracked in git.
"""

from __future__ import annotations

import csv
import logging
import os

import pandas as pd

from betmodel import paths

log = logging.getLogger(__name__)

COLUMNS = [
    "home_team", "away_team", "bookmaker",
    "first_seen_unpriced_at",
    # Updated on every sighting, unlike the first. The two answer different
    # questions and only the second one proves an opener: the first bounds how
    # early we started watching, the last bounds how recently we confirmed the
    # book still had no price. A price captured long after the last confirmed
    # sighting may have been posted at any point in that gap.
    "last_seen_unpriced_at",
    # The fixture's local matchday (D50). Empty on rows written before it existed,
    # which stand for the pairing as a whole.
    "matchday",
]

#: ``(home, away, book)`` for an undated row, ``(home, away, book, matchday)`` for
#: a dated one. One dict holds both; the length tells them apart.
Key = tuple

#: Proof strengths, strongest first.
OBSERVED = "observed"
WINDOW = "window"
NONE = ""


def watch_path(league: str) -> str:
    return paths.for_league(league).capture_watch_csv


def load_watch(path: str) -> pd.DataFrame:
    """The file, by position: columns are only ever added at the end.

    It is merged with git's union driver, so a branch that added a column and a
    tick that wrote the older header can leave both headers in it, and rows of
    both widths. Read by name, the wider rows would shift into the wrong columns.
    """
    if not os.path.isfile(path):
        return pd.DataFrame(columns=COLUMNS)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.reader(handle) if r and r[0] != COLUMNS[0]]
    width = len(COLUMNS)
    return pd.DataFrame([(r + [""] * width)[:width] for r in rows], columns=COLUMNS,
                        dtype=str)


KEY_COLUMNS = ["home_team", "away_team", "bookmaker", "matchday"]


def _key(home, away, book, matchday="") -> Key:
    base = (str(home), str(away), str(book))
    return (*base, str(matchday)) if matchday else base


def lookup(stamps: dict[Key, pd.Timestamp], home, away, book, matchday=""):
    """This fixture's own sighting, else the undated one for the pairing."""
    found = stamps.get(_key(home, away, book, matchday))
    return found if found is not None else stamps.get(_key(home, away, book))


def _stamps(path: str, column: str, how: str) -> dict[Key, pd.Timestamp]:
    frame = load_watch(path)
    if frame.empty:
        return {}
    frame = frame.copy()
    # ``format="ISO8601"`` accepts each value on its own terms. Without it pandas
    # infers one format from the first row and coerces everything that does not
    # match it to NaT -- so a single row's precision decides whether the *other*
    # rows are readable. That is not hypothetical: rows written before
    # `dates.stamp` existed carry microseconds, they sorted after the
    # second-precision ones, and every one of them silently vanished. They were
    # the anchor book's rows, which cost a fixture its proof and its bet.
    #
    # `errors="coerce"` stays for a genuinely unparseable value: dropping it
    # withholds a proof, which is the safe direction, where raising would take
    # the whole league's captures down with it.
    frame["seen"] = pd.to_datetime(
        frame[column], utc=True, format="ISO8601", errors="coerce"
    )
    frame = frame.dropna(subset=["seen"])
    grouped = getattr(frame.groupby(KEY_COLUMNS)["seen"], how)()
    return {_key(*key): value for key, value in grouped.items()}


def watched_before(path: str) -> dict[Key, pd.Timestamp]:
    """`Key` -> earliest moment seen unpriced."""
    return _stamps(path, "first_seen_unpriced_at", "min")


def watched_until(path: str) -> dict[Key, pd.Timestamp]:
    """`Key` -> latest moment confirmed still unpriced.

    This is the one that proves an opener. Rows written before the column
    existed have no value here, which is the safe direction: an absent last
    sighting withholds the proof rather than inventing one.
    """
    return _stamps(path, "last_seen_unpriced_at", "max")


def record_unpriced(
    observations, *, path: str, observed_at: str
) -> int:
    """Log each (fixture, book) seen without a price. Returns rows added.

    ``observations`` are ``(home, away, book, matchday)``. One row each, never more. The first sighting is written once and never
    moves; the last is overwritten on every tick. Keeping every observation as its
    own row would grow the file by every unpriced fixture on every tick forever,
    and the only thing the intermediate ones add is already carried by the last.

    The last sighting is not bookkeeping. It is what makes the opener proof
    survive a gap in capture: an unpriced sighting from two days ago proves
    nothing about a price captured today, because the book may have posted at any
    point in between and nobody was looking.
    """
    rows = [
        {
            "home_team": str(home),
            "away_team": str(away),
            "bookmaker": str(book),
            "first_seen_unpriced_at": observed_at,
            "last_seen_unpriced_at": observed_at,
            "matchday": str(day[0]) if day else "",
        }
        for home, away, book, *day in observations
    ]
    if not rows:
        return 0

    existing = load_watch(path)
    known = set(
        existing[KEY_COLUMNS].apply(tuple, axis=1)
    ) if not existing.empty else set()

    # Two ticks in one run can see the same pair; de-duplicate within the batch.
    batch: dict[tuple, dict] = {}
    for row in rows:
        batch[tuple(row[c] for c in KEY_COLUMNS)] = row

    # Refresh the last sighting on pairs already on file, and append the rest.
    touched = 0
    if not existing.empty:
        keys = existing[KEY_COLUMNS].apply(tuple, axis=1)
        hit = keys.isin(batch.keys())
        touched = int(hit.sum())
        existing.loc[hit, "last_seen_unpriced_at"] = observed_at

    deduped = [row for key, row in batch.items() if key not in known]
    if not deduped and not touched:
        return 0

    combined = pd.concat([existing, pd.DataFrame(deduped)], ignore_index=True)[COLUMNS]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    combined.to_csv(path, index=False, encoding="utf-8")
    log.info("recorded %d new and refreshed %d unpriced observation(s) -> %s",
             len(deduped), touched, os.path.basename(path))
    return len(deduped)


def record_recalled(sighting: tuple[str, str, str, str], *, path: str,
                    observed_at: str) -> None:
    """An unpriced sighting made earlier, before the fixture was being asked about (D54).

    Only ever *adds*: the first sighting may move earlier and the last later. The
    fixture's own sightings, if it has any, are as good as this one.
    """
    frame = load_watch(path)
    if not frame.empty:
        hit = frame[KEY_COLUMNS].apply(tuple, axis=1) == tuple(map(str, sighting))
        if hit.any():
            row = frame.index[hit][0]
            first, last = "first_seen_unpriced_at", "last_seen_unpriced_at"
            frame.loc[row, first] = min(frame.loc[row, first], observed_at)
            frame.loc[row, last] = max(frame.loc[row, last], observed_at)
            frame.to_csv(path, index=False, encoding="utf-8")
            return
    record_unpriced([sighting], path=path, observed_at=observed_at)


def watching_since(history: pd.DataFrame) -> pd.Timestamp | None:
    """The earliest moment we ever captured anything for this league.

    Taken over the WHOLE history, closes included, not just the opens. A close
    tick is also a moment we looked, and using a subset would date the start of
    watching later than it was and wrongly withhold the window proof.
    """
    if history.empty:
        return None
    stamps = pd.to_datetime(history["fetched_at"], utc=True, errors="coerce").dropna()
    return stamps.min() if len(stamps) else None


def opener_proof(
    *, home, away, bookmaker, captured_at, kickoff, watched, since, horizon,
    watched_last=None, max_gap=None, matchday="",
) -> str:
    """Why a captured price may be called this book's opener.

    ``observed`` is the strong proof and the only one that covers a fixture
    already inside the lookahead when capture began. ``window`` covers the
    reverse case. An empty string means the book may have been quoting before we
    ever looked, so the price is a first *sighting* and not an opener.

    **Both proofs assume we were watching continuously, and one of them now
    checks.** An unpriced sighting only rules out an earlier price if nobody
    stopped looking in between; a gap lets the book post at any point inside it,
    unobserved. That is not hypothetical -- an exhausted API account refused every
    Pinnacle call for two days while `observed` would still have certified the
    price fetched afterwards, on the strength of a sighting 2d06h stale.

    So ``observed`` now requires the *last* confirmed unpriced sighting to be
    within ``max_gap`` of the capture. Callers that pass neither ``watched_last``
    nor ``max_gap`` get the old behaviour, which is why the anchor path passes
    both.

    **A sighting made after the price proves nothing about it.** Without the
    matchday, a pairing that met again overwrote its own last sighting, and the
    gap to the earlier price came out negative and passed: 15 of Liga MX's 134
    ``observed`` openers were certified that way (D50). ``matchday`` picks this
    fixture's own sightings, and a later one is refused.

    One implementation because two callers need the same verdict, and a second
    copy would be free to drift.
    """
    seen = lookup(watched, home, away, bookmaker, matchday)
    if seen is not None and captured_at is not None and seen < captured_at:
        if max_gap is None:
            return OBSERVED
        last = lookup(watched_last or {}, home, away, bookmaker, matchday)
        if last is not None and pd.Timedelta(0) <= captured_at - last <= max_gap:
            return OBSERVED
        # Watched once, then not recently enough for the price to be pinned to a
        # window we had eyes on. Falls through rather than returning: the window
        # proof may still cover it on its own terms.
    if kickoff is not None and since is not None and (kickoff - horizon) >= since:
        return WINDOW
    return NONE
