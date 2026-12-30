#!/usr/bin/env python3
"""Walk-forward replay of the production fit, for trialling a model setting.

Before every match date the production recipe is refitted on strictly earlier
matches, and that date's fixtures are priced and calibrated exactly as the engine
calibrates them. Each season is then scored three ways:

* **against Pinnacle's no-vig close**, on the home share ``p_home / (p_home +
  p_away)``. That split is all the model contributes once the anchor has set the
  draw, and the close is a far less noisy yardstick than the result.
* **against the result**, by log loss.
* **by the signal rule replayed on the bet books' historical openers**, scored by
  closing-line value: the Pinnacle no-vig close times the price taken, minus one.
  That is how thresholds here are validated (D31); profit is too noisy.

It imports the recipe rather than restating it -- the fit, the blend, the devig
and the draw anchor -- because a copy is free to drift, and five copies of the
fit once agreed on a 27% error.

**Once the league's capture began, the anchor is admitted as the engine admits
it.** Such a fixture is anchored only by the captured opener
`engine._anchor_admission` accepts -- `observed` after `ANCHOR_PROOF_CUTOVER`,
any proof (`legacy`) before it, or an exemption -- and a fixture left without
one does not bet, as production publishes it `unanchored`. Before this, the
replay read every opener in the match table, `window` ones included, and priced
an unanchored fixture raw. In Liga MX's Duel replay every bet came from exactly
those fixtures, so the tally that decides the unpause (D35) was counting bets
production could never make.

The boundary is the first capture and not the cutover, because the cutover only
sets how strong the proof must be; refusing an unanchored fixture has no date.

Earlier fixtures keep the historical replay, its gaps included: their openers
carry no capture proof, so `require_price_proof` is not applied, and a fixture
with no Pinnacle opener is priced raw rather than refused, which is how the
uncalibrated rule was measured in D31. ``score(..., anchor_gate=False)`` replays
every fixture that way, which is what the research recorded before this used.

    python scripts/walkforward.py csl --xi 0.004
    python scripts/walkforward.py ligamx --blend 0.5 --start 2024-01-01
    python scripts/walkforward.py ligamx --book duel
    python scripts/walkforward.py csl --aux-weight 0       # League One off (D42)

Research only: it reads the committed tables and writes nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from betmodel import paths  # noqa: E402
from betmodel.config import load_league  # noqa: E402
from betmodel.config.schema import LeagueConfig  # noqa: E402
from betmodel.dates import local_matchday  # noqa: E402
from betmodel.dates import parse_date_only_series  # noqa: E402,F401  (tests use it)
from betmodel.models import auxiliary, team_offset  # noqa: E402
from betmodel.models.poisson import Outcome  # noqa: E402
from betmodel.odds import capture_store, capture_watch  # noqa: E402
from betmodel.odds.reduce import collapse_opens  # noqa: E402
from betmodel.signals import debias  # noqa: E402
from betmodel.signals import engine  # noqa: E402
from betmodel.signals.ev import devig  # noqa: E402
from betmodel.xg.blend import recompute  # noqa: E402

RESULT = {"H": 0, "D": 1, "A": 2}
SIDES = ("home", "draw", "away")
LEGS = ("h", "d", "a")
START = {"csl": "2024-03-01", "ligamx": "2024-01-01"}


def configure(config: LeagueConfig, *, xi=None, blend=None, shrink=None,
              aux_weight=None, aux_shared_level=False) -> LeagueConfig:
    """The league's config with any trialled model setting replaced.

    ``shrink`` is a k to shrink with, or 0 to turn shrinkage off. ``aux_weight``
    is the weight of every configured auxiliary competition (D42), or 0 to pool
    none; ``aux_shared_level`` fits them on the primary's level instead of their
    own.
    """
    model = config.model
    changes = {}
    if xi is not None:
        changes["xi"] = xi
    if blend is not None:
        changes["xg_blend"] = dataclasses.replace(
            model.xg_blend, xg=blend, goals=round(1.0 - blend, 6))
    if shrink is not None:
        changes["shrinkage"] = dataclasses.replace(
            model.shrinkage, enabled=shrink > 0, k=shrink or model.shrinkage.k)
    sources = model.auxiliary
    if aux_weight is not None:
        sources = () if aux_weight == 0 else tuple(
            dataclasses.replace(a, weight=aux_weight) for a in sources)
    if aux_shared_level:
        sources = tuple(dataclasses.replace(a, own_level=False) for a in sources)
    if sources != model.auxiliary:
        changes["auxiliary"] = sources
    return dataclasses.replace(config, model=dataclasses.replace(model, **changes))


def describe_auxiliary(config: LeagueConfig, loaded) -> str:
    """The pooled competitions as the header prints them, e.g.
    ``league_one:0.5/own(712 rows)``. A configured one whose file could not be
    read says so: the log that would have said it is silenced here."""
    enabled = config.model.enabled_auxiliary
    if not enabled:
        return "off"
    rows = {r.source.id: len(r) for r in loaded}
    return ",".join(
        f"{a.id}:{a.weight:g}/{'own' if a.own_level else 'shared'}"
        f"({f'{rows[a.id]} rows' if a.id in rows else 'missing'})"
        for a in enabled)


def predict(league: str, config: LeagueConfig, start: str,
            matches_path: str | None = None,
            auxiliary_rows: list | None = None) -> pd.DataFrame:
    """Played matches from ``start`` on, each priced by a fit on earlier ones.

    Adds the model's 1X2 as ``raw_h/raw_d/raw_a`` and the weaker side's weighted
    evidence as ``evidence``. A club absent from the training window is skipped,
    as the engine skips it.

    Where the league corrects clubs by their market offset (D38), the walk-forward
    starts a window earlier so the first priced day has residuals to learn from,
    each day's offsets are fitted on residuals of strictly earlier days, and the
    applied shift is kept as ``offset``. The loop is the model layer's own
    ``team_offset.walk_forward``, so the replay and production cannot drift.

    The config's enabled auxiliary competitions (D42) are loaded as production
    loads them, unless ``auxiliary_rows`` supplies them; each day's fit gets
    their matches strictly before the day.
    """
    frame = pd.read_csv(matches_path or paths.for_league(league).matches_csv)
    loaded = (auxiliary.load_enabled(league, config)
              if auxiliary_rows is None else auxiliary_rows)
    frame, _ = recompute(frame, config)  # the target under this config's blend
    history = team_offset.played_history(frame)

    settings = config.model.team_offset
    begin = pd.Timestamp(start)
    first = begin - pd.DateOffset(months=settings.window_months) if settings.enabled else begin
    days = sorted(history.loc[history["_day"] >= first, "_day"].unique())
    priced = team_offset.walk_forward(history, config, days, loaded)
    if settings.enabled:
        priced = _apply_offsets(history, priced, config)
    priced = priced[history.loc[priced.index, "_day"] >= begin]
    return history.join(priced, how="inner")


def _apply_offsets(history: pd.DataFrame, priced: pd.DataFrame,
                   config: LeagueConfig) -> pd.DataFrame:
    res = team_offset.residuals(history, priced, config)
    priced = priced.copy()
    priced["offset"] = 0.0
    fitted: dict = {}
    for index in priced.index:
        day, home, away = history.loc[index, ["_day", "Home", "Away"]]
        if day not in fitted:
            fitted[day] = team_offset.estimate(res, day, config.model.team_offset)
        offsets = fitted[day]
        row = priced.loc[index]
        adjusted = offsets.adjust(Outcome(row["raw_h"], row["raw_d"], row["raw_a"]), home, away)
        priced.loc[index, ["raw_h", "raw_d", "raw_a", "offset"]] = (
            adjusted.home, adjusted.draw, adjusted.away, offsets.shift(home, away))
    return priced


def _prices(row, prefix: str, phase: str):
    odds = tuple(row.get(f"{prefix}_{phase}_{leg}") for leg in LEGS)
    return odds if all(pd.notna(o) and o > 1.0 for o in odds) else None


def _live_kickoff(row, gate_from):
    """The kickoff, when it falls under the engine's anchor gate; else None."""
    kickoff = pd.to_datetime(row.get("kickoff_utc"), utc=True, errors="coerce")
    if pd.isna(kickoff) or gate_from is None or kickoff < gate_from:
        return None
    return kickoff


def _admitted_anchor(league: str, config: LeagueConfig, row, kickoff, opens: dict):
    """The anchor production would calibrate this fixture with, or None.

    The captured opener, not the match table's copy of it: the table keeps any
    opener with a proof, `window` included, and the engine refuses `window`
    after the cutover. A private helper of the engine's, used rather than
    restated for the same reason the fit is.
    """
    book = config.signals.debias.anchor_book
    day = local_matchday(kickoff.to_pydatetime(), config.timezone)
    record = opens.get((row["Home"], row["Away"], day, book))
    if record is None or not engine._anchor_admission(
            (league, row["Home"], row["Away"], day, book), record):
        return None
    return (record["home_odds"], record["draw_odds"], record["away_odds"])


def score(league: str, config: LeagueConfig, frame: pd.DataFrame,
          book: str | None = None, *, anchor_gate: bool = True,
          opens: dict | None = None, gate_from=None) -> pd.DataFrame:
    """One row per fixture: calibrated probabilities, the close, and any bet.

    ``book`` replays the rule on that one bet book's prices, rather than on the
    best of all of them -- how a league earns back a book it was paused on (D35).

    ``anchor_gate`` applies the engine's anchor admission to fixtures kicking off
    from ``gate_from`` on; see the module docstring. ``opens`` is the captured
    openers keyed as `reduce.collapse_opens` keys them, and ``gate_from`` the
    moment capture began; each is read from the league's capture files when not
    given.
    """
    anchor = config.odds.book(config.signals.debias.anchor_book).schema_prefix \
        if config.signals.debias.anchor_book else None
    books = [b.schema_prefix for b in config.odds.bet_books
             if b.schema_prefix and (book is None or b.key == book)]
    signals = config.signals
    gated = anchor_gate and anchor is not None
    if gated and opens is None:
        opens = collapse_opens(league, config)
    if gated and gate_from is None:
        gate_from = capture_watch.watching_since(capture_store.load_history(
            paths.for_league(league).capture_history_csv))
    rows = []
    for _, row in frame.iterrows():
        raw = (row["raw_h"], row["raw_d"], row["raw_a"])
        kickoff = _live_kickoff(row, gate_from) if gated else None
        if kickoff is not None:
            opener = _admitted_anchor(league, config, row, kickoff, opens)
        else:
            opener = _prices(row, anchor, "open") if anchor else None
        probs, method = debias.apply(raw, signals.debias, anchor_odds=opener)
        # As `engine._decide`: judged on the wrong probabilities, so never a bet.
        unanchored = (kickoff is not None
                      and signals.debias.method == debias.MARKET_ANCHOR
                      and method != debias.MARKET_ANCHOR)
        close_odds = _prices(row, "pinnacle", "close")
        close = devig(close_odds) if close_odds else None
        out = {"season": row["Season"], "result": RESULT[row["Res"]],
               "p_h": probs[0], "p_d": probs[1], "p_a": probs[2],
               "c_h": np.nan, "c_d": np.nan, "c_a": np.nan, "clv": np.nan, "pnl": np.nan,
               "side": "", "unanchored": unanchored}
        if close:
            out.update(c_h=close[0], c_d=close[1], c_a=close[2])
            # The rule, as `engine._decide` applies it: best price per side,
            # highest-EV side, then the bar, then the long-shot cap.
            best = {}
            for i, side in enumerate(SIDES):
                if side not in signals.sides:
                    continue
                quoted = [row.get(f"{p}_open_{LEGS[i]}") for p in books]
                quoted = [o for o in quoted if pd.notna(o) and o > 1.0]
                if quoted:
                    best[i] = max(quoted)
            if best:
                pick = max(best, key=lambda i: probs[i] * best[i])
                odds = best[pick]
                fires = (
                    not unanchored
                    and probs[pick] * odds - 1.0 > signals.ev_min
                    and (signals.odds_cap is None or odds <= signals.odds_cap)
                    and row["evidence"] >= signals.min_team_evidence
                )
                if fires:
                    out.update(side=SIDES[pick], clv=close[pick] * odds - 1.0,
                               pnl=odds - 1.0 if out["result"] == pick else -1.0)
        rows.append(out)
    return pd.DataFrame(rows)


def _interval(values: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    if len(values) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report(scored: pd.DataFrame) -> pd.DataFrame:
    """Per season and overall: the three scores."""
    def summarise(group: pd.DataFrame) -> dict:
        closed = group.dropna(subset=["c_h"])
        share = closed["p_h"] / (closed["p_h"] + closed["p_a"])
        target = closed["c_h"] / (closed["c_h"] + closed["c_a"])
        probs = group[["p_h", "p_d", "p_a"]].to_numpy()
        taken = probs[np.arange(len(group)), group["result"].to_numpy()]
        bets = group.dropna(subset=["clv"])
        low, high = _interval(bets["clv"].to_numpy())
        return {
            "fixtures": len(group), "with_close": len(closed),
            "unanchored": int(group["unanchored"].sum()),
            "xent_close": float(-(target * np.log(share)
                                  + (1 - target) * np.log(1 - share)).mean()),
            "log_loss": float(-np.log(taken).mean()),
            "bets": len(bets), "draws": int((bets["side"] == "draw").sum()),
            "clv": float(bets["clv"].mean()) if len(bets) else float("nan"),
            "clv_low": low, "clv_high": high, "clv_sum": float(bets["clv"].sum()),
            "roi": float(bets["pnl"].mean()) if len(bets) else float("nan"),
        }
    rows = {season: summarise(g) for season, g in scored.groupby("season", sort=False)}
    rows["all"] = summarise(scored)
    return pd.DataFrame.from_dict(rows, orient="index")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("league")
    parser.add_argument("--xi", type=float)
    parser.add_argument("--blend", type=float, help="xG weight of the target, 0..1")
    parser.add_argument("--shrink", type=float, help="shrinkage k, or 0 for none")
    parser.add_argument("--start", help="first match date priced")
    parser.add_argument("--book", help="replay on this bet book's prices only")
    parser.add_argument("--aux-weight", type=float,
                        help="weight of every auxiliary competition, or 0 for none "
                             "(D42); omitted, the league's own")
    parser.add_argument("--aux-shared-level", action="store_true",
                        help="pool auxiliary matches on the primary's level")
    args = parser.parse_args(argv)

    logging.disable(logging.WARNING)
    config = configure(load_league(args.league), xi=args.xi, blend=args.blend,
                       shrink=args.shrink, aux_weight=args.aux_weight,
                       aux_shared_level=args.aux_shared_level)
    loaded = auxiliary.load_enabled(args.league, config)
    frame = predict(args.league, config, args.start or START[args.league],
                    auxiliary_rows=loaded)
    table = report(score(args.league, config, frame, book=args.book))
    model = config.model
    if model.ensemble.enabled:
        print(f"{args.league}: this replays the plain fit and its team offset, NOT the ensemble "
              "the league publishes (D63); for that see research/ligamx_model_upgrade/lab.py")
    print(f"{args.league}: xi={model.xi} blend={model.xg_blend.xg} "
          f"shrink={model.shrinkage.k if model.shrinkage.enabled else 'off'} "
          f"ev_min={config.signals.ev_min} sides={','.join(config.signals.sides)}"
          f" aux={describe_auxiliary(config, loaded)}"
          f"{f' book={args.book}' if args.book else ''}")
    print(table.to_string(float_format="{:.4f}".format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
