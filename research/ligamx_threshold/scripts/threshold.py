"""Validate signals.ev_min for Liga MX on Duel's openers. Rules: ../PLAN.md."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ligamx_calibration", "scripts"))
from lib import *
from collections import Counter
from betmodel.dates import local_matchday
from betmodel.odds.reduce import collapse_opens

GRID = (0.0, 0.025, 0.05, 0.075, 0.10)
cfg = load_league("ligamx"); S = cfg.signals; opens = collapse_opens("ligamx", cfg)
F = annotate(wf.predict("ligamx", cfg, "2026-07-01")); drop = Counter()

def candidates(weight):
    rows = []
    for _, r in F.iterrows():
        ko = pd.to_datetime(r.kickoff_utc, utc=True, errors="coerce")
        if pd.isna(ko): drop["no kickoff"] += 1; continue
        day = local_matchday(ko.to_pydatetime(), cfg.timezone)
        anchor = wf._admitted_anchor("ligamx", cfg, r, ko, opens)
        duel = opens.get((r.Home, r.Away, day, "duel"))
        why = ("no admitted anchor" if anchor is None else "no duel opener" if duel is None
               else "no clean close" if not r.clean else "thin" if r.evidence < S.min_team_evidence else None)
        if why: drop[why] += 1; continue
        p = debias.pool((r.raw_h, r.raw_d, r.raw_a), anchor, weight)
        ev, i, odds = max((p[i] * duel[f"{s}_odds"] - 1, i, duel[f"{s}_odds"]) for i, s in ((0, "home"), (2, "away")))
        rows.append(dict(day=r._day, home=r.Home, away=r.Away, side="HDA"[i], odds=odds, ev=ev, clv=r.close[i] * odds - 1,
                         won=r.Res == "HDA"[i], proof=duel["proof"] or "none",
                         lag_h=(duel["captured_at"] - opens[(r.Home, r.Away, day, "pinnacle")]["captured_at"]).total_seconds() / 3600))
    return pd.DataFrame(rows).sort_values("day", kind="stable").reset_index(drop=True)

def slope(x, y):
    rng = np.random.default_rng(1); b = np.polyfit(x, y, 1)[0]; d = []
    for _ in range(4000):
        i = rng.integers(0, len(x), len(x)); d.append(np.polyfit(x[i], y[i], 1)[0])
    return b, *np.percentile(d, [2.5, 97.5])

for label, w in (("production w 0.38", S.debias.pool_weight), ("[T4, description] opener only w 0", 0.0)):
    drop.clear(); c = candidates(w)
    if w: c.to_pickle(os.path.join(HERE, "threshold_candidates.pkl")); print("excluded:", dict(drop))
    print(f"\n== {label}: {len(c)} candidates {c.day.min().date()}..{c.day.max().date()}, max EV {c.ev.max():+.3f}, "
          f"mean EV {c.ev.mean():+.3f}, mean CLV {c.clv.mean():+.3f}")
    print("T1 slope %+.3f [%+.3f, %+.3f]" % slope(c.ev.to_numpy(), c.clv.to_numpy()))
    half = c.day <= c.day.iloc[len(c) // 2]
    for t in GRID:
        b = c[c.ev > t]; lo, hi = boot(b.clv) if len(b) > 2 else (np.nan, np.nan)
        print(f"  EV>{t:<5} bets {len(b):3d}  CLV {b.clv.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  total {b.clv.sum():+.2f}  "
              f"halves {b.clv[half].mean():+.3f} ({half[b.index].sum()}) / {b.clv[~half].mean():+.3f} ({(~half)[b.index].sum()})  "
              f"P&L {(b.odds * b.won - 1).sum():+.1f}u")
