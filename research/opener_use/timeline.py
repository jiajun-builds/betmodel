#!/usr/bin/env python3
"""One row a match, from the raw captures: who posted when, at what price, and the closes.

    PYTHONPATH=src OUT=<scratch dir> python research/opener_use/timeline.py

Reads odds_capture_history.csv, capture_watch.csv and pinnacle_listing.json, not the
openers in matches.csv. A time is when we first held the price, so the book posted it
between its last unpriced sighting (`*_absent`) and then.

`order` says which of a soft book and Pinnacle was first:
  soft first      Pinnacle was seen unpriced after the soft price was held
  pinnacle first  the soft book was seen unpriced after Pinnacle's price was held
  soft first?     by capture time only; pinnacle first? likewise
"""
import os, sys
import numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); os.chdir(R); sys.path.insert(0, R + "/src")
from betmodel import paths  # noqa: E402
from betmodel.config import load_league  # noqa: E402
from betmodel.dates import local_matchday  # noqa: E402
from betmodel.odds import capture_store, requote  # noqa: E402
from betmodel.odds.reduce import collapse_opens  # noqa: E402
from betmodel.signals.ev import devig  # noqa: E402

SOFT = {"ligamx": ("duel",), "csl": ("duel", "onexbet")}
EXCHANGES = ("betfair_ex_eu", "betfair_ex_uk", "matchbook")
KEY = ["home", "away", "matchday"]


def build(league):
    cfg = load_league(league); lp = paths.for_league(league)
    h = capture_store.load_history(lp.capture_history_csv).copy()
    for c in ("commence_time", "fetched_at"): h[c] = pd.to_datetime(h[c], utc=True, format="ISO8601", errors="coerce")
    for c in ("home_odds", "draw_odds", "away_odds"): h[c] = pd.to_numeric(h[c], errors="coerce")
    h = h.dropna(subset=["commence_time", "fetched_at", "home_odds", "draw_odds", "away_odds"])
    h["matchday"] = [local_matchday(k.to_pydatetime(), cfg.timezone) for k in h.commence_time]
    h = h.rename(columns={"home_team": "home", "away_team": "away"}).sort_values("fetched_at")
    w = pd.read_csv(lp.capture_watch_csv, dtype=str, keep_default_na=False)
    w["seen"] = pd.to_datetime(w.last_seen_unpriced_at.where(w.last_seen_unpriced_at != "", w.first_seen_unpriced_at), utc=True, format="ISO8601", errors="coerce")
    if "matchday" not in w: w["matchday"] = ""
    # Sightings before D50 carry no day: they belong to the pair's next match after them.
    meets = h.drop_duplicates(KEY)[[*KEY, "commence_time"]].sort_values("commence_time"); absent = {}
    for r in w.dropna(subset=["seen"]).sort_values("seen").itertuples():
        day = r.matchday or next((m.matchday for m in meets[(meets.home == r.home_team) & (meets.away == r.away_team)].itertuples() if m.commence_time > r.seen), "")
        absent[(r.home_team, r.away_team, day, r.bookmaker)] = r.seen
    proof = {k: v.get("proof", "") for k, v in collapse_opens(league, cfg).items()}
    out = {}
    for r in h[h.snapshot_type == "open"].drop_duplicates([*KEY, "bookmaker"]).itertuples():
        b = r.bookmaker
        if b != "pinnacle" and b not in SOFT[league]: continue
        k = (r.home, r.away, r.matchday); d = out.setdefault(k, dict(league=league, home=k[0], away=k[1], matchday=k[2]))
        landed = requote._landed(r)
        d.update({"kickoff": r.commence_time, f"{b}_at": r.fetched_at, f"{b}_held": landed, f"{b}_absent": absent.get((*k, b)), f"{b}_proof": proof.get((*k, b), ""),
                  **{f"{b}_{s}": v for s, v in zip("hda", (r.home_odds, r.draw_odds, r.away_odds))}})
    c = h[(h.snapshot_type == "close") & (h.fetched_at <= h.commence_time + pd.Timedelta(minutes=1))]
    for tag, books in (("pc", ("pinnacle",)), ("xc", EXCHANGES)):
        for k, g in c[c.bookmaker.isin(books)].groupby(KEY):
            if k not in out: continue
            last = g[g.fetched_at == g.fetched_at.max()]; o = last[["home_odds", "draw_odds", "away_odds"]].to_numpy(float); m = (1 / o).sum(1) - 1
            # An exchange has almost no margin, so its prices only need scaling to 1; one over 2% out is a thin market.
            p, ok = (np.array([devig(tuple(v)) for v in o]), m < .10) if tag == "pc" else ((1 / o) / (1 / o).sum(1, keepdims=True), abs(m) < .02)
            if ok.any(): out[k].update({**{f"{tag}_{s}": v for s, v in zip("hda", p[ok].mean(0))}, f"{tag}_margin": m[ok].mean(), f"{tag}_books": int(ok.sum())})
    T = pd.DataFrame(out.values()).sort_values("kickoff").reset_index(drop=True)
    for b in SOFT[league]:
        for c_ in (f"{b}_absent", "pinnacle_absent"): T[c_] = pd.to_datetime(T[c_], utc=True)
        both = T[f"{b}_held"].notna() & T.pinnacle_at.notna(); late = pd.Timedelta(minutes=5)
        T[f"{b}_order"] = np.select([~both, T.pinnacle_absent.notna() & (T.pinnacle_absent > T[f"{b}_at"]) & (T.pinnacle_at > T[f"{b}_at"]), T[f"{b}_absent"].notna() & (T[f"{b}_absent"] > T.pinnacle_at) & (T[f"{b}_at"] > T.pinnacle_at),
                                    T.pinnacle_at > T[f"{b}_at"] + late, T[f"{b}_at"] > T.pinnacle_at + late], ["", "soft first", "pinnacle first", "soft first?", "pinnacle first?"], "same tick")
    return T


if __name__ == "__main__":
    for l in ("ligamx", "csl"):
        T = build(l); T.to_pickle(f"{os.environ['OUT']}/tl_{l}.pkl"); done = T[T.kickoff < pd.Timestamp.now(tz="UTC")]
        print(f"\n## {l}: {len(T)} matches, {len(done)} played | Pinnacle opener {done.pinnacle_at.notna().sum()} (proof {done.pinnacle_proof.value_counts().to_dict()})"
              f" | Pinnacle close {done.pc_h.notna().sum()} margin {done.pc_margin.median():.3f} | exchange close {done.xc_h.notna().sum()} margin {done.xc_margin.median():.3f}")
        for b in SOFT[l]:
            g = done[done[f"{b}_order"] != ""]; gap = (g.pinnacle_at - g[f"{b}_at"]).dt.total_seconds() / 3600
            print(f"  {b}: {done[f'{b}_at'].notna().sum()} openers, {len(g)} with both |", g[f"{b}_order"].value_counts().to_dict()); print("   hours Pinnacle came later, by order:", {k: [round(x, 1) for x in gap[g[f"{b}_order"] == k].quantile([.25, .5, .75])] for k in g[f"{b}_order"].unique()})
