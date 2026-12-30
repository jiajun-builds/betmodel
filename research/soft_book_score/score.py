#!/usr/bin/env python3
"""Is the model closer to Pinnacle's close than a soft book's opener was?

Every match with a book opener and a clean Pinnacle close is scored, not only the
ones that would have been bets, so a model change can be judged on hundreds of
matches instead of a handful of CLV readings. Offline: it reads the committed
tables and calls no provider.

PRIMARY MEASURE, fixed before the first run: mean KL(close || book opener) minus
KL(close || model), x1000, paired by match, bootstrapped by match week (matches in a
week share a fit, so they are not independent). Above 0 means the model is closer.

THE FREEZE. The model may only know what was known when the book posted:
  captured opener  fitted on matches strictly before the capture day
  archive opener   no posting time is stored, so strictly before kickoff - 7 days
                   (the median lead of captured openers); 13 days, the longest
                   lead seen, is the harsh check
`matchday` is the leaky fit most earlier studies used, kept to show what it flatters.

The close is devigged as the engine devigs it, and one with a margin over 5% is not a
yardstick (D40). Clubs under the league's `min_team_evidence` are left out, as live.

    PYTHONPATH=src python research/soft_book_score/score.py ligamx csl
"""
import dataclasses, logging, os, sys
import numpy as np, pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(R); sys.path[:0] = [R + "/src", R + "/scripts"]
from betmodel import paths  # noqa: E402
from betmodel.config import load_league  # noqa: E402
from betmodel.dates import local_matchday  # noqa: E402
from betmodel.models import auxiliary, team_offset as to  # noqa: E402
from betmodel.models.poisson import Outcome  # noqa: E402
from betmodel.odds.reduce import collapse_opens  # noqa: E402
from betmodel.signals.ev import devig  # noqa: E402
from betmodel.xg.blend import recompute  # noqa: E402
logging.disable(logging.WARNING)

START = "2024-01-01"
BOOKS = {"ligamx": ("betano", "duel"), "csl": ("onexbet", "duel")}
MAX_CLOSE_MARGIN = 0.05
FITS = ("frozen", "harsh", "matchday")


def triple(row, book, phase):
    o = tuple(row.get(f"{book}_{phase}_{x}") for x in "hda")
    return tuple(map(float, o)) if all(pd.notna(v) and v > 1 for v in o) else None


def kl(q, p):
    q, p = np.asarray(q), np.asarray(p)
    return float((q * np.log(q / p)).sum() * 1000)


def kl_parts(q, p):
    """KL split into the draw's share of it and the home/away split's."""
    d = kl((q[1], 1 - q[1]), (p[1], 1 - p[1]))
    return d, kl(q, p) - d


class Freezer:
    """Production's fit and club offsets, as they stood on any day."""

    def __init__(self, league, cfg):
        self.cfg = cfg
        frame, _ = recompute(pd.read_csv(paths.for_league(league).matches_csv, low_memory=False), cfg)
        self.h = to.played_history(frame)
        self.aux = auxiliary.load_enabled(league, cfg)
        days = sorted(self.h["_day"].unique())
        self.res = to.residuals(self.h, to.walk_forward(self.h, cfg, days, self.aux), cfg)

    def price(self, wanted):
        """{key: (index, day)} -> {key: (probabilities, evidence)}"""
        by_day, out = {}, {}
        for key, (ix, day) in wanted.items():
            by_day.setdefault(day, []).append((key, ix))
        for day, items in by_day.items():
            past = self.h[self.h["_day"] < day]
            target = self.h.loc[sorted({ix for _, ix in items})].copy()
            target["_day"] = day
            p = to.walk_forward(pd.concat([past, target]), self.cfg, [day], self.aux)
            off = to.estimate(self.res, day, self.cfg.model.team_offset)
            for key, ix in items:
                if ix not in p.index:
                    continue
                r = p.loc[ix]
                o = off.adjust(Outcome(r.raw_h, r.raw_d, r.raw_a),
                               self.h.Home[ix], self.h.Away[ix])
                out[key] = ((o.home, o.draw, o.away), r.evidence)
        return out


def table(league, cfg=None):
    cfg = cfg or load_league(league)
    fz = Freezer(league, cfg); opens = collapse_opens(league, cfg)
    rows, wanted, dropped = {}, {}, {"no clean close": 0}
    for ix, r in fz.h[fz.h["_day"] >= START].iterrows():
        close = triple(r, "pinnacle", "close")
        ok = close and sum(1 / v for v in close) - 1 <= MAX_CLOSE_MARGIN
        ko = pd.to_datetime(r.get("kickoff_utc"), utc=True, errors="coerce")
        day = local_matchday(ko.to_pydatetime(), cfg.timezone) if pd.notna(ko) else None
        for book in BOOKS[league]:
            rec = opens.get((r.Home, r.Away, day, book)) if day else None
            o = (rec["home_odds"], rec["draw_odds"], rec["away_odds"]) if rec else triple(r, book, "open")
            if o is None:
                continue
            if not ok:
                dropped["no clean close"] += 1; continue
            md = r["_day"]
            if rec:
                seen = rec["captured_at"].tz_convert(cfg.timezone).tz_localize(None).normalize()
                post = harsh = min(seen, md)
            else:
                post, harsh = md - pd.Timedelta(days=7), md - pd.Timedelta(days=13)
            k = (ix, book)
            rows[k] = dict(league=league, book=book, day=md, fx=f"{r.Home} v {r.Away} {md.date()}",
                           season=r.Season, res="HDA".index(r.Res), odds=o, close=devig(close),
                           captured=bool(rec), lead=(md - post).days, opener=devig(o),
                           pin=(lambda p: devig(p) if p else None)(triple(r, "pinnacle", "open")))
            for name, d in zip(FITS, (post, harsh, md)):
                wanted[(k, name)] = (ix, d)
    for (k, name), (p, ev) in fz.price(wanted).items():
        rows[k][name] = p; rows[k]["ev_" + name] = ev
    D = pd.DataFrame(rows.values()); n = len(D)
    D = D[D[list(FITS)].notna().all(axis=1)]; dropped["club unseen"] = n - len(D); n = len(D)
    D = D[D[["ev_frozen", "ev_harsh"]].min(axis=1) >= (cfg.signals.min_team_evidence or 0)]
    dropped["thin club"] = n - len(D)
    D["week"] = D.day.dt.to_period("W").astype(str)
    print(f"\n#### {league}: {len(D)} scored openers; left out {dropped}")
    return D.reset_index(drop=True)


def boot(x, week, n=4000, seed=0):
    """95% interval of the mean, resampling whole match weeks."""
    g = pd.DataFrame({"x": np.asarray(x, float), "w": np.asarray(week)}).groupby("w").x.agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])


def line(Z, fit="frozen"):
    b = np.array([kl(q, p) for q, p in zip(Z.close, Z.opener)])
    m = np.array([kl(q, p) for q, p in zip(Z.close, Z[fit])])
    ll = np.array([np.log(p[r] / o[r]) for p, o, r in zip(Z[fit], Z.opener, Z.res)])
    lo, hi = boot(b - m, Z.week); a, c = boot(ll, Z.week)
    return (f"n{len(Z):4d}  book {b.mean():5.1f}  model {m.mean():5.1f}  gain {(b-m).mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}]"
            f"  closer on {(m<b).mean():3.0%}  | results log loss gain {ll.mean():+.4f} [{a:+.4f},{c:+.4f}]")


def period(d):
    return "2024" if d.year == 2024 else "2025" if d.year == 2025 else "2026 to 14 Jul" if d < pd.Timestamp("2026-07-15") else "2026 from 15 Jul"


def bets(Z, bar, fit="frozen"):
    out = []
    for _, r in Z.iterrows():
        e, i = max((r[fit][i] * r.odds[i] - 1, i) for i in (0, 2))
        if e > bar:
            out.append((r.close[i] * r.odds[i] - 1, r.odds[i] * (r.res == i) - 1, r.week))
    b = pd.DataFrame(out, columns=["clv", "pl", "week"])
    if len(b) < 5:
        return f"n{len(b)}"
    lo, hi = boot(b.clv, b.week)
    return f"n{len(b):3d} CLV {b.clv.mean():+.1%} [{lo:+.1%},{hi:+.1%}] P&L {b.pl.sum():+.1f}u"


def report(D):
    for book, Z in D.groupby("book"):
        mg = np.mean([sum(1 / v for v in o) - 1 for o in Z.odds])
        print(f"\n== {Z.league.iloc[0]} / {book}: margin {mg:.1%}, captured {Z.captured.sum()} of {len(Z)}, median lead {Z.lead.median():.0f}d")
        for f in FITS:
            print(f"  {f:16} {line(Z, f)}")
        for p, Y in Z.groupby(Z.day.map(period)):
            if len(Y) >= 15:
                print(f"  {p:16} {line(Y)}")
        parts = np.array([kl_parts(q, o) + kl_parts(q, m) for q, o, m in zip(Z.close, Z.opener, Z.frozen)]).mean(0)
        print(f"  where the error is: draw book {parts[0]:.1f} model {parts[2]:.1f} | home/away split book {parts[1]:.1f} model {parts[3]:.1f}")
        P = Z[Z.pin.notna()]
        if len(P) >= 15:
            k = lambda c: np.mean([kl(q, p) for q, p in zip(P.close, P[c])])
            print(f"  with a Pinnacle opener (n{len(P)}): book {k('opener'):.1f} model {k('frozen'):.1f} Pinnacle opener {k('pin'):.1f}")
        for t in (.05, .10, .20):
            print(f"  model-only bets, EV>{t:.2f}: {bets(Z, t)}")


if __name__ == "__main__":
    for lg in sys.argv[1:] or ("ligamx", "csl"):
        D = table(lg)
        if os.environ.get("OUT"):
            D.to_pickle(os.path.join(os.environ["OUT"], f"score_{lg}.pkl"))
        report(D)
