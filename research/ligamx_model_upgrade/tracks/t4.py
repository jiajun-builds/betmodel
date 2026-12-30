"""Track t4: ratings built from Pinnacle's closes on past matches. See BRIEF.md."""
import sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson
lg = lambda p: np.log(p / (1 - p)); sg = lambda z: 1 / (1 + np.exp(-z)); G = np.arange(10); DAY = np.timedelta64(1, "D")


def grid(lh, la):
    """1X2 from independent Poisson means, 0-9 goals, normalised. Vectorised."""
    a = poisson.pmf(G[None], np.atleast_1d(lh)[:, None]); b = poisson.pmf(G[None], np.atleast_1d(la)[:, None])
    m = a[:, :, None] * b[:, None, :]; m /= m.sum((1, 2), keepdims=True); i, j = np.indices((10, 10))
    return np.stack([m[:, i > j].sum(1), m[:, i == j].sum(1), m[:, i < j].sum(1)], 1)


def invert(q):
    """(home, away) expected goals whose Poisson grid gives the no-vig close q."""
    tab = invert.tab
    if tab is None:
        s, d = np.meshgrid(np.linspace(1.0, 5.0, 81), np.linspace(-2.6, 2.6, 105), indexing="ij"); ok = s - abs(d) > .1
        s, d = s[ok], d[ok]; P = grid((s + d) / 2, (s - d) / 2); tab = invert.tab = (s, d, P)
    from scipy.optimize import least_squares
    s, d, P = tab; k = ((P - q) ** 2).sum(1).argmin()
    f = lambda t: (grid(np.exp(t[0]), np.exp(t[1]))[0] - q)[:2]
    return np.exp(least_squares(f, np.log([(s[k] + d[k]) / 2, (s[k] - d[k]) / 2]), xtol=1e-10).x)
invert.tab = None


class Market:
    """Every quantity for a day comes from rows strictly before that day."""
    def __init__(self, lab):
        h = lab.h.sort_values("_day"); self.h = h; self.lab = lab
        self.teams = sorted(set(h.Home) | set(h.Away)); self.ix = {t: i for i, t in enumerate(self.teams)}; self.n = len(self.teams)
        self.H = h.Home.map(self.ix).to_numpy(); self.A = h.Away.map(self.ix).to_numpy(); self.D = h._day.to_numpy().astype("datetime64[D]")
        self.Q = h[["close_h", "close_d", "close_a"]].to_numpy(float); self.mar = h.close_margin.to_numpy()
        self.z = lg(self.Q[:, 0] / (self.Q[:, 0] + self.Q[:, 2])); self.dr = lg(self.Q[:, 1])
        s = h.Season.astype(str).to_numpy(); u = {x: i for i, x in enumerate(pd.unique(s))}; self.S = np.array([u[x] for x in s]); self.u = u
        self.gd = {"xg": (h.HxG - h.AxG).to_numpy(float), "goals": (h.HG - h.AG).to_numpy(float), "blend": (h["HExpG+"] - h["AExpG+"]).to_numpy(float)}
        self.tot = (h["HExpG+"] + h["AExpG+"]).to_numpy(float)
        self.lam = None

    def implied(self):
        if self.lam is None:
            self.lam = np.full((len(self.D), 2), np.nan)
            for k in np.where(np.isfinite(self.Q).all(1))[0]: self.lam[k] = invert(self.Q[k])
        return self.lam

    def weights(self, day, seas, xi, disc, cap):
        m = (self.D < day) & np.isfinite(self.z) & (self.mar <= cap)
        return m, np.exp(-xi * ((day - self.D[m]) / DAY)) * disc ** np.clip(seas - self.S[m], 0, None)

    def rate(self, day, seas, H, A, *, xi, lam, lam_d=None, kind="share", disc=1.0, cap=.06, dq=True):
        """Prediction for pairs (H, A): home-share logit z and draw logit d ('share') or expected goals ('goals')."""
        m, w = self.weights(day, seas, xi, disc, cap); n = self.n; h, a = self.H[m], self.A[m]; r = np.arange(m.sum())
        ev = np.bincount(h, w, n) + np.bincount(a, w, n); bad = np.minimum(ev[H], ev[A]) < .3
        def ridge(X, y, l, free):
            P = np.eye(X.shape[1]) * l; P[-free:, -free:] = np.eye(free) * 1e-6
            return np.linalg.solve(X.T @ (X * w[:, None]) + P, X.T @ (w * y))
        if kind == "share":
            X = np.zeros((len(r), n + 1)); X[r, h] = 1; X[r, a] = -1; X[:, n] = 1; b = ridge(X, self.z[m], lam, 1)
            z = b[H] - b[A] + b[n]
            Y = np.zeros((len(r), n + 2)); Y[r, h] = 1; Y[r, a] += 1; Y[:, n] = 1; Y[:, n + 1] = self.z[m] ** 2 if dq else 0
            c = ridge(Y, self.dr[m], lam_d, 2); d = c[H] + c[A] + c[n] + c[n + 1] * z ** 2
            z[bad] = np.nan; return z, d
        L = np.log(self.implied()[m]); k = len(r)
        X = np.zeros((2 * k, 2 * n + 2)); X[r, h] = 1; X[r, n + a] = 1; X[r, 2 * n] = 1
        X[k + r, a] = 1; X[k + r, n + h] = 1; X[k + r, 2 * n + 1] = 1; w = np.r_[w, w]
        b = ridge(X, np.r_[L[:, 0], L[:, 1]], lam, 2); lh = np.exp(b[H] + b[n + A] + b[2 * n]); la = np.exp(b[A] + b[n + H] + b[2 * n + 1])
        q = grid(lh, la); z, d = lg(q[:, 0] / (q[:, 0] + q[:, 2])), lg(q[:, 1]); z[bad] = np.nan; return z, d


def surprise(M, day, H, A, *, perf, xi_s):
    """Decayed sum of (goal difference shown - goal difference the close implied), home club minus away club."""
    L = M.implied(); e = M.gd[perf] - (L[:, 0] - L[:, 1]); m = (M.D < day) & np.isfinite(e)
    w = np.exp(-xi_s * ((day - M.D[m]) / DAY)); s = (w * e[m]); s = np.bincount(M.H[m], s, M.n) - np.bincount(M.A[m], s, M.n)
    return s[H] - s[A]


def history(M, rate_cfg, feats, lag=7, start="2023-09-15"):
    """For every past match: what the rating said `lag` days before it, and the surprise features then."""
    Z = np.full(len(M.D), np.nan); X = np.full((len(M.D), len(feats)), np.nan)
    for d in np.unique(M.D[M.D >= np.datetime64(start)]):
        k = np.where(M.D == d)[0]; day = d - lag * DAY
        Z[k] = M.rate(day, M.S[k[0]], M.H[k], M.A[k], **rate_cfg)[0]
        for j, f in enumerate(feats): X[k, j] = surprise(M, day, M.H[k], M.A[k], **f)
    return Z, X


def with_surprise(M, rate_cfg, feats, pen=20.0, trace=None):
    """Rating plus b * surprise; b by ridge on past matches' (close - rating), rows before the day only."""
    Z, X = history(M, rate_cfg, feats); e = M.z - Z; good = np.isfinite(e) & np.isfinite(X).all(1) & (M.mar <= .06)
    def predict(past, fx, day):
        day = np.datetime64(day, "D"); H, A = fixtures_of(M, fx); z, d = M.rate(day, season_index(M, fx), H, A, **rate_cfg)
        m = good & (M.D < day); F = X[m]
        if m.sum() >= 30:
            b = np.linalg.solve(F.T @ F + pen * np.eye(F.shape[1]), F.T @ e[m])
            z = z + np.stack([surprise(M, day, H, A, **f) for f in feats], 1) @ b
            if trace is not None: trace.append((day, *b.round(4)))
        return join(z, d)
    return predict


def join(z, d):
    pd_ = sg(d); return np.stack([(1 - pd_) * sg(z), pd_, (1 - pd_) * (1 - sg(z))], 1)


def pool(P, Q, w):
    """w on P, 1-w on Q, log-linear; Q alone where P is missing."""
    w = np.asarray(w, float); w = w[:, None] if w.ndim else w
    r = np.exp(w * np.log(P) + (1 - w) * np.log(Q)); r /= r.sum(1, keepdims=True); return np.where(np.isfinite(r), r, Q)


def fixtures_of(M, f):
    return f.Home.map(M.ix).to_numpy(), f.Away.map(M.ix).to_numpy()


def season_index(M, f):
    """The fixture's own tournament; one not yet seen in the data comes next."""
    return M.u.get(str(f.Season.iloc[0]), len(M.u))


def market(M, **c):
    def predict(past, fx, day):
        H, A = fixtures_of(M, fx); return join(*M.rate(np.datetime64(day, "D"), season_index(M, fx), H, A, **c))
    return predict


BEST = dict(rate_cfg=dict(kind="share", xi=.02, lam=.1, lam_d=1.2, disc=1.0, cap=.06), feats=[dict(perf="blend", xi_s=.02)], pen=20.0)


def best(lab):
    """Recommended: ridge rating on past closes plus recent blend-over-close surprise. No production pool."""
    return with_surprise(Market(lab), **BEST)


if __name__ == "__main__":
    import time; from lab import Lab
    lab = Lab(); M = Market(lab); go = lambda P, n, **c: lab.score(P, track="t4", name=n, config=c)
    stage = sys.argv[1]
    if stage == "1":
        h = lab.h; print(h.groupby("Season").agg(n=("Home", "size"), close=("close_h", "count"), first=("_day", "min"), margin=("close_margin", "median")))
        t = time.time(); L = M.implied(); print("invert s", time.time() - t, "max err", np.nanmax(abs(grid(*L[np.isfinite(L[:, 0])].T) - M.Q[np.isfinite(L[:, 0])])), np.nanmean(L, 0), "played mean blend", h[["HExpG+", "AExpG+"]].mean().tolist())
        for xi in (.002, .004, .008, .015):
            c = dict(kind="share", xi=xi, lam=.3, lam_d=1.2, disc=1.0, cap=.06); go(market(M, **c), f"a share xi{xi}", **c)
        for xi in (.004, .008):
            c = dict(kind="goals", xi=xi, lam=.3, disc=1.0, cap=.06); go(market(M, **c), f"b goals xi{xi}", **c)

    base = dict(kind="share", xi=.02, lam=.3, lam_d=1.2, disc=1.0, cap=.06)
    if stage == "2":
        for k in (dict(xi=.02), dict(xi=.03), dict(xi=.05), dict(lam=.1), dict(lam=1.0), dict(lam_d=4.0), dict(disc=.7), dict(disc=.4)):
            c = {**base, **k}; go(market(M, **c), f"a share {k}", **c)
        c = dict(kind="goals", xi=.02, lam=.3, disc=1.0, cap=.06); go(market(M, **c), "b goals xi.02", **c)
    if stage == "3":
        for f in ([dict(perf="xg", xi_s=.02)], [dict(perf="goals", xi_s=.02)], [dict(perf="blend", xi_s=.02)], [dict(perf="blend", xi_s=.05)], [dict(perf="xg", xi_s=.005)]):
            tr = []; go(with_surprise(M, base, f, trace=tr), f"c {f[0]}", rate=base, feats=f, pen=20.0); print("   b", tr[0], tr[len(tr)//2], tr[-1])
    B = lambda x=.02: [dict(perf="blend", xi_s=x)]
    if stage == "4":
        r0 = {**base, "xi": .015, "lam": .1}
        for n, k, f in (("xi.015 lam.1", {}, .02), ("xi.02 lam.1", dict(xi=.02), .02), ("xi.01 lam.1", dict(xi=.01), .02), ("xi.015 lam.03", dict(lam=.03), .02), ("xi_s.03", {}, .03), ("xi_s.012", {}, .012)):
            r = {**r0, **k}; P, _ = go(with_surprise(M, r, B(f)), f"c blend {n}", rate=r, feats=B(f), pen=20.0)
            if n == "xi.015 lam.1": P0 = P
        for w in (.5, .7): go(pool(P0, lab.base, w), f"d pool rating {w} production", rate=r0, feats=B(), pen=20.0, w=w)
    if stage == "5":
        r = {**base, "xi": .02, "lam": .1}; P, m = lab.score(with_surprise(M, r, B()), track="t4_rerun", name="same as c blend xi.02 lam.1", config="rerun, not a new setting", quiet=True)
        pure = lab.run(lab.production(correction=False)); T = lab.T; C = T[["close_h", "close_d", "close_a"]].to_numpy(); ok = np.isfinite(C).all(1) & (T.close_margin.to_numpy() <= .05)
        go(pool(P, lab.base, .7), "d pool .7 production, xi.02", rate=r, feats=B(), pen=20.0, w=.7)
        go(pool(P, pure, .7), "d pool .7 pure, xi.02", rate=r, feats=B(), pen=20.0, w=.7, other="pure")
        ws = np.linspace(0, 1.2, 25); K = np.array([np.where(ok, (np.where(ok[:, None], C, 1) * np.log(np.where(ok[:, None], C, 1) / pool(P, pure, w))).sum(1), 0) for w in ws]); D = T._day.to_numpy(); chosen = []
        for f in T.freeze:
            q = (D < np.datetime64(f)) & ok; chosen.append(ws[K[:, q].sum(1).argmin()] if q.sum() >= 40 else .7)
        go(pool(P, pure, np.array(chosen)), "d pool walk-forward weight, pure", rate=r, feats=B(), pen=20.0, w="walk-forward, .7 until 40 closes", other="pure"); print("   weights", pd.Series(chosen).groupby(T.Season.to_numpy()).mean().to_dict())
        for n, k, f in (("disc.7", dict(disc=.7), B()), ("xg+goals apart", {}, [dict(perf="xg", xi_s=.02), dict(perf="goals", xi_s=.02)]), ("goals-kind", dict(kind="goals"), B())):
            go(with_surprise(M, {**r, **k}, f), f"c {n}", rate={**r, **k}, feats=f, pen=20.0)
        L = M.implied(); g = L[:, 0] - L[:, 1]; M.gd["placebo"] = g + np.random.default_rng(0).permutation(M.gd["blend"] - g)
        go(with_surprise(M, r, [dict(perf="placebo", xi_s=.02)]), "c PLACEBO shuffled surprise", rate=r, feats="shuffled across matches, seed 0", pen=20.0)
    if stage == "6":
        r = BEST["rate_cfg"]; c = {**r, "xi": .03}; go(with_surprise(M, c, B()), "c blend xi.03 lam.1", rate=c, feats=B(), pen=20.0)
        P, m = go(best(lab), "BEST (rerun of c blend xi.02 lam.1)", **BEST); print(m["by_tournament"], m["logloss_ci"], m["ci"], m["bets"])
        x = P / P.sum(1, keepdims=True); print("nan rows", (~np.isfinite(P).all(1)).sum(), "mean P", x.mean(0), "production", lab.base.mean(0), "closes", np.nanmean(lab.T[["close_h", "close_d", "close_a"]], 0))
    if stage == "leak":
        import types
        P = lab.run(best(lab))
        # leak test: scramble everything on or after a cut; prices frozen on the cut must not move
        for cut in ("2024-04-12", "2024-10-18", "2025-03-07", "2025-10-17"):
            g = lab.T[(lab.T.freeze >= cut)]; day = g.freeze.min(); g = g[g.freeze == day]; h = lab.h.astype({'HG': float, 'AG': float}); late = h._day >= day; rng = np.random.default_rng(1)
            for k in ("close_h", "close_d", "close_a"): h.loc[late, k] = rng.uniform(.2, .4, late.sum())
            for k in ("HxG", "AxG", "HG", "AG", "HExpG+", "AExpG+"): h.loc[late, k] = rng.uniform(0, 4, late.sum())
            q = best(types.SimpleNamespace(h=h))(None, g, day); print("leak test", day.date(), len(g), "largest move", abs(q - P[lab.T.index.isin(g.index)]).max())
