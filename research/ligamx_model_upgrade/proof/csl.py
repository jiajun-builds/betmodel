#!/usr/bin/env python3
"""The Liga MX ensemble, every setting unchanged, on a league it was never tuned on.

PRIMARY, fixed before the run: CSL matches from 2024-03-01, priced 7 days before kickoff,
KL(no-vig Pinnacle close || model) x1000 on closes with margin <= 10%, new minus CSL's own
production, 95% interval by match week. Passes if the interval is wholly below 0.
Everything else printed is secondary. Offline. Output: csl.txt.
"""
import dataclasses, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "soft_book_score"))
from score import *  # noqa: E402,F403  (kl, boot, devig, triple, collapse_opens; also chdirs to the repo)
from betmodel.models.ensemble import Ensemble  # noqa: E402
from betmodel.signals.debias import pool  # noqa: E402

T0, OUT = time.time(), open(os.path.join(HERE, "csl.txt"), "w")


def say(*a):
    print(*a, flush=True); print(*a, file=OUT, flush=True)


class Cached(Ensemble):
    """Production does not depend on any ensemble setting, so variants share its prices."""
    memo: dict = {}

    def production(self, fixtures, day):
        key = (day, tuple(fixtures.Home), tuple(fixtures.Away))
        if key not in self.memo:
            self.memo[key] = super().production(fixtures, day)
        return self.memo[key].copy()


csl = load_league("csl")
base = load_league("ligamx").model.ensemble
frame = pd.read_csv(paths.for_league("csl").matches_csv, low_memory=False)
aux = auxiliary.load_enabled("csl", csl)


def build(margin):
    e = dataclasses.replace(base, enabled=True, locations={},
                            correction=dataclasses.replace(base.correction, max_close_margin=margin))
    return Cached(frame, dataclasses.replace(csl, model=dataclasses.replace(csl.model, ensemble=e)), aux)


def run(E, H, weight=None):
    keep = E.settings
    if weight is not None:
        E.settings = dataclasses.replace(keep, state_space_weight=weight)
    new, old = (np.full((len(H), 3), np.nan) for _ in range(2))
    for md, ix in H.groupby("_day").indices.items():
        fx, day = H.iloc[ix][["Home", "Away", "Round"]], pd.Timestamp(md) - pd.Timedelta(days=7)
        old[ix], new[ix] = E.production(fx, day), E.price(fx, day)
    E.settings = keep
    return new, old


def kls(C, P):
    return np.array([kl(q, p) for q, p in zip(C, P)])


def compare(name, new, old, mask, close, week):
    m = mask & np.isfinite(new).all(1) & np.isfinite(old).all(1)
    if m.sum() < 5:
        return say(f"  {name:34} n{m.sum():4d}")
    a, b = kls(close[m], new[m]), kls(close[m], old[m]); lo, hi = boot(a - b, week[m])
    say(f"  {name:34} n{m.sum():4d}  new {a.mean():6.2f}  rival {b.mean():6.2f}  diff {(a-b).mean():+6.2f}"
        f" [{lo:+.2f}, {hi:+.2f}]  closer on {(a < b).mean():.1%}")
    return lo, hi


def logloss(name, new, old, mask, res, week):
    m = mask & np.isfinite(new).all(1) & np.isfinite(old).all(1); i = np.flatnonzero(m)
    a, b = -np.log(new[i, res[i]]), -np.log(old[i, res[i]]); lo, hi = boot(a - b, week[m])
    say(f"  {name:34} n{len(i):4d}  new {a.mean():.4f}  rival {b.mean():.4f}  diff {(a-b).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


E = build(0.10)
H = E.history[E.history["_day"] >= "2024-03-01"].reset_index(drop=True)
new, old = run(E, H)
C, mg = H[["close_h", "close_d", "close_a"]].to_numpy(float), H.close_margin.to_numpy()
week, year = H._day.dt.to_period("W").astype(str).to_numpy(), H._day.dt.year.to_numpy()
res = H.Res.map({"H": 0, "D": 1, "A": 2}).to_numpy(int)
wide, tight = mg <= 0.10, mg <= 0.05
priced = np.isfinite(old).all(1)
stored, blend = E.history, to.played_history(recompute(frame, csl)[0]).reset_index(drop=True)
say(f"CSL {H._day.min().date()} to {H._day.max().date()}: {len(H)} played, {np.isfinite(mg).sum()} with a close, "
    f"{wide.sum()} margin<=10%, {tight.sum()} <=5%, median margin {np.nanmedian(mg):.3f}; production prices {priced.sum()}")
say(f"no xG: {H.HxG.isna().sum()}; rows where the stored xG blend differs from the config's: "
    f"{int((np.abs(stored['HExpG+'] - pd.to_numeric(blend['HExpG+'])) > 0.002).sum())}; training rows {len(E.training)}, "
    f"first {E.training._day.min().date()}")

say("\nPRIMARY: KL to the close x1000, margin <= 10%, new minus production")
lo, hi = compare("all", new, old, wide, C, week)
say("  =>", "PASS" if hi < 0 else "FAIL", "(interval wholly below 0 required)")
for y in np.unique(year):
    compare(f"season {y}", new, old, wide & (year == y), C, week)
say("\nLog loss on results")
logloss("all priced", new, old, priced, res, week)
for y in np.unique(year):
    logloss(f"season {y}", new, old, priced & (year == y), res, week)

say("\nSECONDARY (b): halves alone, margin <= 10%")
halves = {}
for name, w in (("state-space only", 1.0), ("correction only", 0.0)):
    halves[name] = run(E, H, w)[0]
    compare(name, halves[name], old, wide, C, week)
    for y in np.unique(year):
        compare(f"  {name} {y}", halves[name], old, wide & (year == y), C, week)
    logloss(f"  {name}, results", halves[name], old, priced, res, week)
    say(f"  {name}: fell back to production on {int((np.abs(halves[name] - old).max(1) < 1e-12).sum())} matches")

say("\nSECONDARY (extra, for the half-year effect): new vs production by half of the calendar year")
h2 = (H._day.dt.month >= 7).to_numpy()
compare("Jan-Jun", new, old, wide & ~h2, C, week); compare("Jul-Dec", new, old, wide & h2, C, week)

say("\nSECONDARY (c): against 1xBet's opener, margin <= 10%")
opens, X, captured, posted_early = collapse_opens("csl", csl), np.full((len(H), 3), np.nan), 0, 0
for i, r in H.iterrows():
    ko = pd.to_datetime(r.get("kickoff_utc"), utc=True, errors="coerce")
    rec = opens.get((r.Home, r.Away, local_matchday(ko.to_pydatetime(), csl.timezone), "onexbet")) if pd.notna(ko) else None
    o = (rec["home_odds"], rec["draw_odds"], rec["away_odds"]) if rec else triple(r, "onexbet", "open")
    if o:
        X[i] = devig(o); captured += bool(rec)
say(f"  1xBet openers {np.isfinite(X).all(1).sum()}, captured {captured}, rest from the archive")
compare("new vs 1xBet opener", new, X, wide & priced, C, week)
compare("production vs 1xBet opener", old, X, wide & priced, C, week)
for y in np.unique(year):
    compare(f"new vs 1xBet {y}", new, X, wide & (year == y), C, week)

say("\nSECONDARY (d): pooled 0.38/0.62 with Pinnacle's opener, margin <= 10%")
pn, pp, pin = (np.full((len(H), 3), np.nan) for _ in range(3))
for i, r in H.iterrows():
    o = triple(r, "pinnacle", "open")
    if o and priced[i]:
        pn[i], pp[i], pin[i] = pool(tuple(new[i]), o, 0.38), pool(tuple(old[i]), o, 0.38), devig(o)
compare("new pooled vs production pooled", pn, pp, wide, C, week)
for y in np.unique(year):
    compare(f"season {y}", pn, pp, wide & (year == y), C, week)
compare("new pooled vs opener alone", pn, pin, wide, C, week)
compare("production pooled vs opener alone", pp, pin, wide, C, week)
logloss("new pooled vs prod pooled, results", pn, pp, np.isfinite(pn).all(1), res, week)

say("\nSECONDARY (a): margin 5%")
compare("score at 5%, trained at 10%", new, old, tight, C, week)
E5 = build(0.05); new5, _ = run(E5, H)
say(f"  training rows at 5%: {len(E5.training)}")
compare("score and train at 5%", new5, old, tight, C, week)
compare("train at 5%, score at 10%", new5, old, wide, C, week)
print(f"{time.time() - T0:.0f}s")
