"""Track t3: the fitting target, and how expected goals become 1X2. See BRIEF.md.

A model is one dict, DEFAULTS plus changes. DEFAULTS is production.
  target   blend (xG share); cap (max of a side's xG and of its goals); power (fit y^p, map
           back with 1/p, rescale to the same mean); gd_free/gd_w (weight gd_w per goal of
           margin beyond gd_free)
  grid     kind poisson | dc (rho) | biv (cov = shared goals) | nb (disp: var = m + disp m^2)
  draw     None or dict(on=close|result, x=[features], prior=sd-like ridge, xi, months):
           draw logit = model draw logit + correction fitted on past matches
  temp     None or dict(on=close|result, ...): slope on the logit home share before club offsets
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import to  # noqa: E402
from scipy.special import gammaln  # noqa: E402

DEFAULTS = dict(xi=.0015, months=24, k=6.0, blend=.5, cap=None, power=1.0, gd_free=None, gd_w=1.0,
                kind="poisson", rho=0.0, cov=0.0, disp=0.0, max_goals=9,
                off_xi=.008, off_lam=2.0, off_months=18, correction=True, draw=None, temp=None)
sig = lambda x: 1 / (1 + np.exp(-x)); logit = lambda p: np.log(p / (1 - p))


def glm(ih, ia, yh, ya, w, n):
    """Weighted Poisson pseudo-likelihood by Newton. Columns: attack, defence, const, home."""
    m = len(ih); X = np.zeros((2 * m, 2 * n + 2)); r = np.arange(m)
    X[r, ih] = 1; X[r, n + ia] = 1; X[:, -2] = 1; X[r, -1] = 1; X[m + r, ia] = 1; X[m + r, n + ih] = 1
    y = np.r_[yh, ya]; W = np.r_[w, w]; b = np.zeros(2 * n + 2); b[-2] = np.log(np.average(y, weights=W))
    pin = np.zeros((2, 2 * n + 2)); pin[0, :n] = 1; pin[1, n:2 * n] = 1; P = pin.T @ pin   # sum-to-zero, exact at the optimum
    for _ in range(50):
        mu = np.exp(X @ b); s = np.linalg.solve((X * (W * mu)[:, None]).T @ X + P, X.T @ (W * (y - mu)) - P @ b)
        b = b + s * min(1, 1 / max(np.abs(s).max(), 1e-12))
        if np.abs(s).max() < 1e-10: break
    return b[:n] - b[:n].mean(), b[n:2 * n] - b[n:2 * n].mean(), b[-2] + b[:n].mean() + b[n:2 * n].mean(), b[-1]


def grid(lh, la, c):
    k = np.arange(c["max_goals"] + 1); lh, la = np.asarray(lh, float)[:, None], np.asarray(la, float)[:, None]
    po = lambda m: np.exp(k * np.log(m) - m - gammaln(k + 1))
    if c["kind"] == "nb":
        s = 1 / c["disp"]; nb = lambda m: np.exp(gammaln(k + s) - gammaln(s) - gammaln(k + 1) + s * np.log(s / (s + m)) + k * np.log(m / (s + m)))
        G = nb(lh)[:, :, None] * nb(la)[:, None, :]
    elif c["kind"] == "biv":
        z = np.minimum(c["cov"], .5 * np.minimum(lh, la)); a, b, s = po(lh - z), po(la - z), po(z); G = np.zeros((len(lh), len(k), len(k)))
        for j in k: G[:, j:, j:] += s[:, j, None, None] * a[:, :len(k) - j, None] * b[:, None, :len(k) - j]
    else:
        G = po(lh)[:, :, None] * po(la)[:, None, :]
        if c["kind"] == "dc":
            h, a, r = lh[:, 0], la[:, 0], c["rho"]
            G[:, 0, 0] *= 1 - h * a * r; G[:, 0, 1] *= 1 + h * r; G[:, 1, 0] *= 1 + a * r; G[:, 1, 1] *= 1 - r
    d = np.trace(G, axis1=1, axis2=2); h = np.tril(G, -1).sum((1, 2)); a = np.triu(G, 1).sum((1, 2))
    return np.c_[h, d, a] / (h + d + a)[:, None]


class Rates:
    """Walk-forward expected goals for one target recipe."""
    def __init__(self, c): self.c = c

    def fit(self, past, day):
        c = self.c; p = past[past._day < day]; last = p._day.max()
        p = p[(p._day >= last - pd.DateOffset(months=c["months"]))].dropna(subset=["HxG", "AxG", "HG", "AG"])
        if len(p) < 100: return None
        cap = lambda v: np.minimum(v, c["cap"]) if c["cap"] else v; g = lambda s: cap(p[s].to_numpy(float))
        yh, ya = (c["blend"] * g(x) + (1 - c["blend"]) * g(z) for x, z in (("HxG", "HG"), ("AxG", "AG")))
        w = np.exp(-c["xi"] * (last - p._day).dt.days.to_numpy(float))
        if c["gd_free"] is not None: w = w * c["gd_w"] ** np.maximum(0, np.abs(p.HG - p.AG).to_numpy(float) - c["gd_free"])
        T = sorted(set(p.Home) | set(p.Away)); ix = {t: i for i, t in enumerate(T)}; ih, ia = p.Home.map(ix).to_numpy(), p.Away.map(ix).to_numpy()
        q = c["power"]; at, de, co, ha = glm(ih, ia, yh ** q, ya ** q, w, len(T)); at, de, co, ha = at / q, de / q, co / q, ha / q
        if q != 1 or c["cap"]:   # put the league's scoring level back to the untransformed blend's
            zh, za = (c["blend"] * p[x] + (1 - c["blend"]) * p[z] for x, z in (("HxG", "HG"), ("AxG", "AG")))
            la = np.exp(co + at[ia] + de[ih]); lh = np.exp(co + ha + at[ih] + de[ia]); co += np.log((w * (zh + za)).sum() / (w * (lh + la)).sum())
        e = np.bincount(ih, w, len(T)) + np.bincount(ia, w, len(T))
        def shrink(v):
            m = np.average(v, weights=e); s = m + e / (e + c["k"]) * (v - m); return s + m - np.average(s, weights=e)
        return ix, shrink(at), shrink(de), co, ha

    def price(self, past, fx, day):
        out = np.full((len(fx), 2), np.nan); f = self.fit(past, day)
        if f:
            ix, at, de, co, ha = f
            for n, (h, a) in enumerate(zip(fx.Home, fx.Away)):
                if h in ix and a in ix: h, a = ix[h], ix[a]; out[n] = np.exp(co + ha + at[h] + de[a]), np.exp(co + at[a] + de[h])
        return out


def soft_logistic(X, off, y, w, prior):
    """logit p = off + X b, y may be a probability; ridge prior/2 |b|^2 toward 'no change'."""
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = sig(off + X @ b); s = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + prior * np.eye(len(b)), X.T @ (w * (y - p)) - prior * b); b += s
        if np.abs(s).max() < 1e-9: break
    return b


FEATS = {"one": lambda L, P: np.ones(len(P)), "slope": lambda L, P: logit(P[:, 1]) + 1.0,
         "sup": lambda L, P: np.abs(L[:, 0] - L[:, 1]) - .6, "total": lambda L, P: L.sum(1) - 2.7}
_rates = {}


def make(lab, **over):
    c = {**DEFAULTS, **over}; R = Rates(c); H = lab.h
    key = (id(lab),) + tuple(c[x] for x in ("xi", "months", "k", "blend", "cap", "power", "gd_free", "gd_w"))
    if key not in _rates:
        own = pd.DataFrame(np.nan, index=H.index, columns=["lh", "la"])
        for day, g in H.groupby("_day"): own.loc[g.index] = R.price(H, g, day)
        _rates[key] = own, {}
    own, frozen = _rates[key]; L = own.to_numpy(); ok = np.isfinite(L).all(1); h = H[ok]; L = L[ok]; P = grid(L[:, 0], L[:, 1], c)
    C = h[["close_h", "close_d", "close_a"]].to_numpy(); has = np.isfinite(C).all(1); days = h._day.to_numpy(); hx = h.Home.to_numpy(); ax = h.Away.to_numpy()
    share = lambda Q: logit(Q[:, 0] / (Q[:, 0] + Q[:, 2])); s_own = share(P); s_close = np.where(has, share(np.where(has[:, None], C, 1 / 3)), np.nan)
    res_code = h.Res.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    tset = lab_settings(lab, c)

    def window(day, xi, months):
        lo = np.datetime64(pd.Timestamp(day) - pd.DateOffset(months=months)); d64 = np.datetime64(day); m = (days < d64) & (days >= lo)
        return m, np.exp(-xi * (d64 - days) / np.timedelta64(1, "D"))

    def predict(past, fx, day):
        kf = (day, tuple(fx.index))
        if kf not in frozen: frozen[kf] = R.price(past, fx, day)
        l = frozen[kf]; out = np.full((len(fx), 3), np.nan); good = np.isfinite(l).all(1)
        if not good.any(): return out
        l = l[good]; Q = grid(l[:, 0], l[:, 1], c); d, s = Q[:, 1], share(Q); beta = 1.0
        if c["draw"]:
            D = c["draw"]; m, w = window(day, D["xi"], D["months"]); m = m & has if D["on"] == "close" else m
            if m.sum() >= 60:
                X = np.c_[tuple(FEATS[f](L[m], P[m]) for f in D["x"])]; y = C[m, 1] if D["on"] == "close" else (res_code[m] == 1).astype(float)
                b = soft_logistic(X, logit(P[m, 1]), y, w[m], D["prior"]); d = sig(logit(d) + np.c_[tuple(FEATS[f](l, Q) for f in D["x"])] @ b)
        if c["temp"]:
            D = c["temp"]; m, w = window(day, D["xi"], D["months"]); m = m & (has if D["on"] == "close" else res_code != 1)
            if m.sum() >= 60:
                y = sig(s_close[m]) if D["on"] == "close" else (res_code[m] == 0).astype(float); s0 = s_own[m]
                beta = 1 + soft_logistic(np.c_[s0, np.ones(m.sum())], s0, y, w[m], D["prior"])[0]
        s = beta * s
        if c["correction"]:
            m = has & (days < np.datetime64(day))
            o = to.estimate(pd.DataFrame(dict(day=days[m], home=hx[m], away=ax[m], residual=s_close[m] - beta * s_own[m])), day, tset)
            s = s + [o.shift(a, b) for a, b in zip(fx.Home[good], fx.Away[good])]
        sh = sig(s); out[good] = np.c_[(1 - d) * sh, d, (1 - d) * (1 - sh)]; return out
    return predict


def lab_settings(lab, c):
    import dataclasses
    return dataclasses.replace(lab.cfg.model.team_offset, xi=c["off_xi"], lam=c["off_lam"], window_months=c["off_months"])


def go(lab, name, **over):
    return lab.score(make(lab, **over), track="t3", name=name, config={**DEFAULTS, **over})


DRAW = dict(on="close", x=["one", "sup", "total"], prior=1.0, xi=.002, months=24)
BEST = dict(blend=.7, power=.5, draw=DRAW)


def best(lab):
    return make(lab, **BEST)


if __name__ == "__main__":
    from lab import Lab
    import time; t = time.time(); L = Lab(); print("lab", time.time() - t)
    print("closes by year", L.h.groupby(L.h._day.dt.year).close_h.agg(["size", "count"]).T.to_string())
    d = np.abs(L.run(make(L)) - L.base).max(); print("replica vs production, largest gap", d, time.time() - t)
    if sys.argv[1:] == ["1"]:
        for b in (0., .25, .75, 1.): go(L, f"blend xg={b}", blend=b)
        for q in (2.5, 3.5): go(L, f"cap {q}", cap=q)
        for q in (.5, .75): go(L, f"power {q}", power=q)
        go(L, "downweight wins>2 x0.7", gd_free=2, gd_w=.7)
        for r in (-.05, -.1, .05): go(L, f"dc rho {r}", kind="dc", rho=r)
        go(L, "bivariate cov .1", kind="biv", cov=.1); go(L, "negbin disp .05", kind="nb", disp=.05)
        D = dict(on="close", x=["one"], prior=1.0, xi=.002, months=24)
        for x in (["one"], ["one", "slope"], ["one", "sup", "total"]): go(L, "draw close " + "+".join(x), draw={**D, "x": x})
        go(L, "draw result one+slope", draw={**D, "x": ["one", "slope"], "on": "result"})
        for on in ("close", "result"): go(L, f"temp {on}", temp=dict(on=on, prior=1.0, xi=.002, months=24))
        print(time.time() - t)
    if sys.argv[1:] == ["2"]:
        B = dict(on="close", x=["one", "sup", "total"], prior=1.0, xi=.002, months=24)
        go(L, "p.5 + draw", power=.5, draw=B)
        go(L, "p.35 + draw", power=.35, draw=B); go(L, "p.65 + draw", power=.65, draw=B)
        for b in (.4, .6, .75): go(L, f"p.5 + draw, blend {b}", power=.5, blend=b, draw=B)
        go(L, "p.65 + draw, blend .65", power=.65, blend=.65, draw=B)
        for pr in (.1, 5.): go(L, f"p.5 + draw prior {pr}", power=.5, draw={**B, "prior": pr})
        go(L, "p.5 + draw xi 0", power=.5, draw={**B, "xi": 0.}); go(L, "p.5 + draw xi .005", power=.5, draw={**B, "xi": .005})
        go(L, "p.5 + draw one+sup", power=.5, draw={**B, "x": ["one", "sup"]})
        go(L, "p.5 + draw one+total", power=.5, draw={**B, "x": ["one", "total"]})
        go(L, "p.5 + draw + temp close", power=.5, draw=B, temp=dict(on="close", prior=1.0, xi=.002, months=24))
        go(L, "p.5 + draw, no correction", power=.5, draw=B, correction=False)
    if sys.argv[1:] == ["3"]:
        P, m = go(L, "BEST p.5 + draw, blend .7", **BEST); print(m)
        go(L, "p1 + draw, blend .7", blend=.7, draw=DRAW); go(L, "p.5 + draw, blend .9", power=.5, blend=.9, draw=DRAW)
        # no-look-ahead check: scramble everything from a day on, earlier-frozen prices must not move
        cut = pd.Timestamp("2025-03-01"); early = (L.T.freeze <= cut).to_numpy(); late = L.h._day >= cut; rng = np.random.default_rng(0); n = late.sum()
        for x in ("HG", "AG", "HxG", "AxG"): L.h[x] = L.h[x].astype(float); L.h.loc[late, x] = rng.random(n) * 6
        L.h.loc[late, ["close_h", "close_d", "close_a"]] = rng.dirichlet([1, 1, 1], n); _rates.clear(); Q = L.run(best(L))
        print("scramble: early", early.sum(), np.nanmax(np.abs(Q - P)[early]), "| late", np.nanmax(np.abs(Q - P)[~early]))
