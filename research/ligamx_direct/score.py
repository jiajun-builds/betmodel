"""Grade the Liga MX bets that were alerted, by the plan beside this file.

Reads every committed version of the published signals from git, so a bet counts as it was
first published even if it was withdrawn afterwards. Prints; writes nothing.
"""

import argparse
import io
import json
import os
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

from betmodel import paths
from betmodel.config import load_league
from betmodel.dates import local_matchday
from betmodel.models.team_offset import played_history
from betmodel.signals import held
from betmodel.signals.ev import devig, overround

MAX_MARGIN = 0.05
REGISTERED = "2026-12-30"


def versions(league, ref, since):
    """``(commit time, rows)`` of each committed signals file, oldest first."""
    path = f"public/{league}/signals.json"
    log = subprocess.run(["git", "log", "--reverse", f"--since={since}T00:00:00Z", "--format=%H %cI",
                          ref, "--", path], capture_output=True, text=True, check=True).stdout.split("\n")
    commits = [line.split() for line in log if line]
    blobs = subprocess.run(["git", "cat-file", "--batch"], check=True, capture_output=True,
                           input="".join(f"{sha}:{path}\n" for sha, _ in commits).encode()).stdout
    at = 0
    for _, when in commits:
        end = blobs.index(b"\n", at)
        size = int(blobs[at:end].split()[-1])
        yield when, json.loads(blobs[end + 1:end + 1 + size]).get("signals", [])
        at = end + 1 + size + 1


def first_published(league, config, ref, since, method="raw"):
    """The first bet per fixture and side, and the first price judged per fixture."""
    bets, judged = [], []
    for when, rows in versions(league, ref, since):
        for row in rows:
            if method and row["model"].get("method") != method:
                continue               # published by the rule before this one
            kickoff = datetime.fromisoformat(row["kickoff_utc"].replace("Z", "+00:00"))
            # A paused row may carry the previous model's odds (D64), so its gap is not this rule's.
            gap = row.get("judged") if not method or row["state"] != "paused" else None
            for store, block, by_side in ((bets, row.get("bet"), True), (judged, gap, False)):
                # A match whose date moved is the same match, and the same bet.
                if block and not any(held.same_match(b, row["home_team"], row["away_team"], kickoff)
                                     and (not by_side or b["side"] == block["side"]) for b in store):
                    store.append({
                        "home_team": row["home_team"], "away_team": row["away_team"],
                        "kickoff_utc": row["kickoff_utc"], "day": local_matchday(kickoff, config.timezone),
                        "side": block["side"], "book": block["book"], "odds": block["odds"],
                        "gap": block["ev"], "at": when})
    return pd.DataFrame(bets), pd.DataFrame(judged)


def matches(league, ref):
    """The played matches at ``ref``, so an old checkout cannot make a bet look unplayed."""
    path = f"data/{league}/{os.path.basename(paths.for_league(league).matches_csv)}"
    text = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True, check=True).stdout
    return played_history(pd.read_csv(io.StringIO(text), low_memory=False))


def grade(bets, played):
    """Attach the close and the result, from the nearest date the match was played on."""
    out = []
    for bet in bets.itertuples(index=False):
        row = {**bet._asdict(), "clv": np.nan, "pnl": np.nan, "why": "not played"}
        near = played[(played["Home"] == bet.home_team) & (played["Away"] == bet.away_team)
                      & ((played["_day"] - pd.Timestamp(bet.day)).abs() <= held.SAME_MATCH)]
        if len(near):
            m = near.iloc[0]
            row["pnl"] = bet.odds - 1 if m["Res"] == {"home": "H", "draw": "D", "away": "A"}[bet.side] else -1.0
            close = pd.to_numeric(m[[f"pinnacle_close_{leg}" for leg in "hda"]], errors="coerce").to_numpy(float)
            if not np.isfinite(close).all():
                row["why"] = "no close"
            elif overround(tuple(close)) > MAX_MARGIN:
                row["why"] = "close margin over 5%"
            else:
                row["why"] = ""
                row["clv"] = devig(tuple(close))[["home", "draw", "away"].index(bet.side)] * bet.odds - 1
        out.append(row)
    return pd.DataFrame(out)


def interval(frame, statistic, draws=4000):
    """95% bootstrap over match weeks, so a round's shared luck is not counted as many bets."""
    week = pd.to_datetime(frame["day"]).dt.to_period("W").astype(str)
    groups = [g for _, g in frame.groupby(week)]
    if len(groups) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    values = [statistic(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
              for _ in range(draws)]
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def verdict(graded):
    if len(graded) < 10:
        return f"{len(graded)} graded bets: too few to say anything. Carry on."
    low, high = interval(graded, lambda f: f["clv"].mean())
    if high < 0:
        return "STOP: the whole interval is below 0. The plan says pause."
    if len(graded) < 20:
        return f"{len(graded)} graded bets, no stop. Carry on; the plan needs 20."
    rest = graded["clv"].drop(graded["clv"].idxmax()).mean()
    passes = low > 0 and rest > 0
    return ("Meets" if passes else "Does not meet") + " the plan's bar. It counts only after the final."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--league", default="ligamx")
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--since", default=REGISTERED)
    parser.add_argument("--any-method", action="store_true", help="include bets from earlier rules (a check of this script)")
    args = parser.parse_args()
    config = load_league(args.league)
    bets, judged = first_published(args.league, config, args.ref, args.since,
                                   None if args.any_method else "raw")
    if bets.empty:
        print(f"no bet published since {args.since}; {len(judged)} matches priced")
        return
    played = matches(args.league, args.ref)
    bets = grade(bets, played)
    pd.set_option("display.width", 200)
    print(bets.drop(columns="kickoff_utc").sort_values("day").to_string(index=False, float_format="{:.3f}".format), "\n")
    done = bets[bets["clv"].notna()]
    settled = bets[bets["pnl"].notna()]
    print(f"bets {len(bets)} | played {len(settled)} | graded {len(done)} | results {settled['pnl'].sum():+.1f} units")
    if len(done):
        low, high = interval(done, lambda f: f["clv"].mean())
        rest = done["clv"].drop(done["clv"].idxmax()).mean()
        print(f"CLV mean {done['clv'].mean():+.1%} [{low:+.1%}, {high:+.1%}] | without the best {rest:+.1%} "
              f"| positive {(done['clv'] > 0).mean():.0%}")
    print(verdict(done))
    every = grade(judged, played).dropna(subset=["clv"])
    if len(every) >= 10:
        slope = lambda f: np.polyfit(f["gap"], f["clv"], 1)[0] if f["gap"].nunique() > 1 else np.nan
        low, high = interval(every, slope)
        print(f"description only: slope of CLV on the gap over {len(every)} priced matches "
              f"{slope(every):+.2f} [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    main()
