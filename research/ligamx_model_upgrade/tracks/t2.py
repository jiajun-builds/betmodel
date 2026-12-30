"""Track t2: how fast should team ratings move? See ../BRIEF.md.

A fast Newton fit of production's weighted Poisson, plus: a discount per tournament boundary,
separate attack/defence decay, and tournament-by-tournament ratings regressed at each boundary.
Every variant carries the production club correction, rebuilt on its own walk-forward residuals.
    python t2.py check | a | b | c | d | e | f | g | leak
"""
import sys
import numpy as np, pandas as pd
from scipy.special import gammaln
from lab import Lab, to, Outcome

K = np.arange(10); LF = gammaln(K + 1)
BASE = dict(xi=.0015, lookback=24, k=6.0, gamma=1.0, xi_att=None, xi_def=None, rho=None, tau=None, tau0=None)
OFF = dict(off_xi=.008, off_lam=2.0, off_window=18)


def season_no(s):
    """Clausura 2024 -> 4048, Apertura 2024 -> 4049: one step per tournament boundary."""
    return s.map(lambda x: 2 * int(x.split()[-1]) + x.startswith("Apertura")).to_numpy()


def newton(yh, ya, ih, ia, w, n, tau=0.0, prior=None):
    """Weighted Poisson MLE (tau=0) or MAP with N(prior, 1/tau) ratings. Returns attack, defence, const, home."""
    m = len(yh); y = np.r_[yh, ya]; W = np.r_[w, w]; r = np.arange(2 * m)
    X = np.zeros((2 * m, 2 * n + 2)); X[r, np.r_[ih, ia]] = 1; X[r, n + np.r_[ia, ih]] = 1; X[:, -2] = 1; X[:m, -1] = 1
    b = np.zeros(2 * n + 2); b[-2] = np.log(max((W * y).sum() / W.sum(), 1e-3))
    P = np.zeros((2 * n + 2,) * 2); P[:n, :n] = 1.0; P[n:2 * n, n:2 * n] = 1.0      # fixes the two flat directions only
    t = np.zeros(2 * n + 2); target = np.zeros(2 * n + 2)
    if tau: t[:2 * n] = tau; target[:2 * n] = prior
    for _ in range(60):
        lam = np.exp(X @ b); g = X.T @ (W * (y - lam)) - P @ b - t * (b - target)
        step = np.linalg.solve(X.T @ (X * (W * lam)[:, None]) + P + np.diag(t), g)
        step *= min(1.0, 1.0 / max(np.abs(step).max(), 1e-12)); b = b + step
        if np.abs(step).max() < 1e-10: break
    a, d = b[:n], b[n:2 * n]
    return a - a.mean(), d - d.mean(), b[-2] + a.mean() + d.mean(), b[-1]


def shrink(v, n, k):
    c = np.average(v, weights=n); s = c + n / (n + k) * (v - c); return s + c - np.average(s, weights=n)


def ratings(p, target_season, o):
    """(teams, attack, defence, const, home) from matches `p`, for a match in tournament `target_season`."""
    last = p._day.max(); p = p[p._day >= last - pd.DateOffset(months=o["lookback"])].dropna(subset=["HExpG+", "AExpG+"])
    if len(p) < 100: return None
    teams = np.unique(np.r_[p.Home.to_numpy(str), p.Away.to_numpy(str)]); n = len(teams)
    ih, ia = np.searchsorted(teams, p.Home.to_numpy(str)), np.searchsorted(teams, p.Away.to_numpy(str))
    yh, ya = p["HExpG+"].to_numpy(float), p["AExpG+"].to_numpy(float); age = (p._day.max() - p._day).dt.days.to_numpy(float)
    s = season_no(p.Season); w = np.exp(-o["xi"] * age) * o["gamma"] ** np.maximum(target_season - s, 0)
    if o["rho"] is not None:                                    # one rating per tournament, regressed at each boundary
        prior = np.zeros(2 * n); tau = o["tau0"]
        for z in np.unique(s):
            q = s == z; wz = np.exp(-o["xi"] * (age[q] - age[q].min()))
            a, d, c, h = newton(yh[q], ya[q], ih[q], ia[q], wz, n, tau, prior); prior = o["rho"] * np.r_[a, d]; tau = o["tau"]
        if target_season > s.max(): a, d = prior[:n], prior[n:]
        cc = np.exp(a[ih] + d[ia]); ca = np.exp(a[ia] + d[ih])  # level and home advantage from the whole window
        c = np.log((w * ya).sum() / (w * ca).sum()); h = np.log((w * yh).sum() / (w * cc).sum()) - c
        return teams, a, d, c, h
    count = lambda v: np.bincount(ih, v, n) + np.bincount(ia, v, n)
    if o["xi_att"] is None:
        a, d, c, h = newton(yh, ya, ih, ia, w, n); na = nd = count(w)
    else:
        wa, wd = (np.exp(-x * age) * o["gamma"] ** np.maximum(target_season - s, 0) for x in (o["xi_att"], o["xi_def"]))
        a = newton(yh, ya, ih, ia, wa, n)[0]; d = newton(yh, ya, ih, ia, wd, n)[1]; na, nd = count(wa), count(wd)
        c = np.log((w * ya).sum() / (w * np.exp(a[ia] + d[ih])).sum()); h = np.log((w * yh).sum() / (w * np.exp(a[ih] + d[ia])).sum()) - c
    return teams, shrink(a, na, o["k"]), shrink(d, nd, o["k"]), c, h


def price(past, fixtures, o):
    """1X2 for each fixture; NaN for a club not in the window."""
    out = np.full((len(fixtures), 3), np.nan); S = season_no(fixtures.Season)
    for z in np.unique(S):
        fit = ratings(past, z, o) if len(past) else None
        if fit is None: continue
        teams, a, d, c, h = fit; at = {t: i for i, t in enumerate(teams)}
        for j in np.flatnonzero(S == z):
            i, k = at.get(fixtures.Home.iloc[j]), at.get(fixtures.Away.iloc[j])
            if i is None or k is None: continue
            lh, la = np.exp(c + a[i] + d[k] + h), np.exp(c + a[k] + d[i])
            g = np.outer(np.exp(K * np.log(lh) - lh - LF), np.exp(K * np.log(la) - la - LF)); g /= g.sum()
            out[j] = np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()
    return out


def candidate(lab, correction=True, **kw):
    """predict() for one full configuration, correction rebuilt on this model's own residuals."""
    o = {**BASE, **OFF, **kw}; h = lab.h; off = lab.cfg.model.team_offset
    import dataclasses
    t = dataclasses.replace(off, xi=o["off_xi"], lam=o["off_lam"], window_months=o["off_window"])
    raw = pd.DataFrame(np.nan, index=h.index, columns=["raw_h", "raw_d", "raw_a"], dtype=float)
    for day, g in h.groupby("_day"):
        raw.loc[g.index] = price(h[h._day < day], g, o)
    res = to.residuals(h, raw.dropna(), lab.cfg)
    def predict(past, fixtures, day):
        p = price(past, fixtures, o)
        if not correction: return p
        f = to.estimate(res, day, t); out = p.copy()
        for j, (x, a, b) in enumerate(zip(p, fixtures.Home, fixtures.Away)):
            if np.isfinite(x).all(): q = f.adjust(Outcome(*x), a, b); out[j] = q.home, q.draw, q.away
        return out
    return predict


def run(lab, name, **kw):
    o = {**BASE, **OFF, "blend_xg": .5, "max_goals": 9, "correction": True, **kw}
    return lab.score(candidate(lab, **kw), track="t2", name=name, config=o)


BEST = dict(rho=.9, tau=25., tau0=10., xi=.0015, lookback=24, off_xi=.008, off_lam=2.0, off_window=18)


def best(lab):
    return candidate(lab, **BEST)


if __name__ == "__main__":
    import time
    lab = Lab(); go = sys.argv[1] if len(sys.argv) > 1 else "check"
    if go == "check":
        t = time.time(); P = lab.run(candidate(lab)); print("corrected, max diff", np.nanmax(np.abs(P - lab.base)), "nan rows", np.isnan(P).any(1).sum(), time.time() - t, "s")
        Q = lab.run(candidate(lab, correction=False)); print("pure, max diff", np.nanmax(np.abs(Q - lab.run(lab.production(correction=False)))))
        A = lab.run(candidate(lab, xi_att=.0015, xi_def=.0015)); print("split speeds, equal", np.nanmax(np.abs(A - lab.base)))
    if go == "a":
        base = dict(xi=.0015, lookback=24, shrink=6.0, blend=.5)
        for kw in (dict(xi=.0005), dict(xi=.003), dict(xi=.005), dict(xi=.008), dict(lookback=12), dict(shrink=2.0), dict(shrink=12.0), dict(shrink=20.0)):
            lab.score(lab.production(**kw), track="t2", name="production " + str(kw), config={**base, **OFF, **kw, "correction": True})
    if go == "b":
        for g in (.8, .65, .5, .35, .2): run(lab, f"boundary gamma={g}", gamma=g)
    if go == "c":
        for a, d in ((.004, .0015), (.0015, .004), (.004, .0005), (.0005, .004)): run(lab, f"xi att={a} def={d}", xi_att=a, xi_def=d)
    if go == "d":
        for r, t in ((1., 10.), (.8, 10.), (.6, 10.), (.8, 5.), (.8, 20.), (1., 20.)): run(lab, f"regress rho={r} tau={t}", rho=r, tau=t, tau0=10.)
    if go == "e":
        for r, t in ((.9, 30.), (.9, 45.), (.9, 70.), (.7, 30.), (.9, 20.)): run(lab, f"regress rho={r} tau={t}", rho=r, tau=t, tau0=10.)
        run(lab, "regress rho=0.9 tau=30 xi=.005", rho=.9, tau=30., tau0=10., xi=.005)
        run(lab, "regress rho=0.9 tau=30 tau0=20", rho=.9, tau=30., tau0=20.)
    if go == "f":
        for g, k, x in ((.65, 3., .0015), (.5, 3., .0015), (.65, 3., .0), (.65, 6., .003)): run(lab, f"gamma={g} k={k} xi={x}", gamma=g, k=k, xi=x)
    if go == "g":
        run(lab, "BEST regress rho=0.9 tau=25", **BEST)
        for kw in (dict(tau=15.), dict(rho=1.), dict(off_xi=.004), dict(correction=False)): run(lab, f"BEST with {kw}", **{**BEST, **kw})
    if go == "leak":                                            # scramble the future; earlier prices must not move
        cut = pd.Timestamp("2025-03-01"); early = (lab.T.freeze <= cut).to_numpy(); P = lab.run(best(lab))
        late = lab.h._day >= cut; rng = np.random.default_rng(0)
        for c in ("HExpG+", "AExpG+"): lab.h.loc[late, c] = rng.random(late.sum()) * 6
        lab.h.loc[late, ["pinnacle_close_h", "pinnacle_close_d", "pinnacle_close_a"]] = 1 / rng.dirichlet([1, 1, 1], late.sum()) / 1.02
        D = np.abs(lab.run(best(lab)) - P); print("frozen before cut", np.nanmax(D[early]), "| after", np.nanmax(D[~early]))
