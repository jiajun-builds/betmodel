"""Track t6: (1) how far a model with no market data gets, (2) whether a learned model adds.

    python t6.py prod | pure | learn | ...   each stage builds one Lab and scores through lab.score.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.special import gammaln
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

G = np.arange(10); LF = gammaln(G + 1)


def logit(x): return np.log(x / (1 - x))
def sig(x): return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------ a fast ridge Poisson rating fit
def outcome(lh, la):
    a = np.exp(np.outer(np.log(lh), G) - lh[:, None] - LF); b = np.exp(np.outer(np.log(la), G) - la[:, None] - LF)
    cb = np.cumsum(b, 1); d = (a * b).sum(1); h = (a[:, 1:] * cb[:, :-1]).sum(1); t = a.sum(1) * b.sum(1)
    return np.c_[h, d, t - h - d] / t[:, None]


def poisson_fit(past, day, *, xi, blend, lam, lookback, rho, lam_home):
    """Newton fit of log-goals = level + attack - defence + home, ridge `lam` on clubs.
    `rho` multiplies a match's weight once for every tournament that has begun since it (a stand-in
    for squad turnover); `lam_home` is the ridge on a club's own home advantage, None for none."""
    p = past[past._day >= day - pd.DateOffset(months=lookback)]
    if len(p) < 60: return None
    clubs = sorted(set(p.Home) | set(p.Away)); ix = {c: i for i, c in enumerate(clubs)}; n = len(clubs); m = len(p)
    h = p.Home.map(ix).to_numpy(); a = p.Away.map(ix).to_numpy(); r = np.arange(m)
    half = lambda d: d.dt.year * 2 + (d.dt.month >= 7)
    ago = (day.year * 2 + (day.month >= 7)) - half(p._day).to_numpy()
    w = np.exp(-xi * (day - p._day).dt.days.to_numpy()) * rho ** ago
    y = np.r_[blend * p.HxG + (1 - blend) * p.HG, blend * p.AxG + (1 - blend) * p.AG]
    k = 3 * n + 2; X = np.zeros((2 * m, k))
    X[r, h] = 1; X[r, n + a] = -1; X[r, 2 * n + h] = 1; X[r, -1] = 1; X[m + r, a] = 1; X[m + r, n + h] = -1; X[:, -2] = 1
    X[r, 2 * n + h] = .5; X[m + r, 2 * n + h] = -.5           # club home edge moves supremacy, not total
    pen = np.r_[np.full(2 * n, lam), np.full(n, 1e6 if lam_home is None else lam_home), 1e-6, 1e-6]
    W = np.r_[w, w]; b = np.zeros(k); b[-2] = np.log(np.average(y, weights=W))
    for _ in range(12):
        mu = np.exp(X @ b); step = np.linalg.solve((X * (W * mu)[:, None]).T @ X + np.diag(pen), X.T @ (W * (y - mu)) - pen * b)
        b += step
        if abs(step).max() < 1e-7: break
    return ix, n, b


def poisson_price(fit, fx):
    ix, n, b = fit; out = np.full((len(fx), 2), np.nan)
    for k, (H, A) in enumerate(zip(fx.Home, fx.Away)):
        if H in ix and A in ix:
            h, a = ix[H], ix[A]; e = b[2 * n + h] / 2
            out[k] = np.exp([b[-2] + b[-1] + b[h] - b[n + a] + e, b[-2] + b[a] - b[n + h] - e])
    return out


def stretch(p, s):
    """Multiply the home-share logit by s, the draw left alone."""
    dec = 1 - p[:, 1]; q = sig(s * logit(p[:, 0] / dec)); return np.c_[dec * q, p[:, 1], dec * (1 - q)]


PURE = dict(xi=.0015, blend=.5, lam=3., lookback=24, rho=1., lam_home=None)


def poisson_model(stretch_by=1., **kw):
    cfg = {**PURE, **kw}
    def predict(past, fx, day):
        f = poisson_fit(past, day, **cfg)
        if f is None: return np.full((len(fx), 3), np.nan)
        l = poisson_price(f, fx); out = np.full((len(fx), 3), np.nan); ok = np.isfinite(l).all(1)
        out[ok] = stretch(outcome(l[ok, 0], l[ok, 1]), stretch_by); return out
    return predict


# ------------------------------------------------------------------ ratings inferred from past closes
MARKET = dict(xi_m=.008, lam_m=1., look_m=18)


def market_rating(past, fx, day, *, xi_m, lam_m, look_m):
    """Ridge club ratings on past closes. Returns home-share logit and draw logit for fx."""
    p = past[(past._day >= day - pd.DateOffset(months=look_m)) & (past.close_margin <= .05)].dropna(subset=["close_h"])
    if len(p) < 30: return np.full((len(fx), 2), np.nan)
    clubs = sorted(set(p.Home) | set(p.Away)); ix = {c: i for i, c in enumerate(clubs)}; n = len(clubs)
    def X(f, sgn):
        x = np.zeros((len(f), n + 1)); x[:, -1] = 1
        for k, (h, a) in enumerate(zip(f.Home, f.Away)):
            if h in ix: x[k, ix[h]] += 1
            if a in ix: x[k, ix[a]] += sgn
        return x
    w = np.exp(-xi_m * (day - p._day).dt.days.to_numpy()); out = []
    for y, sgn, lam in ((logit(p.close_h / (p.close_h + p.close_a)), -1, lam_m), (logit(p.close_d), 1, 8.)):
        x = X(p, sgn); pen = np.eye(n + 1) * lam; pen[-1, -1] = 1e-9
        out.append(X(fx, sgn) @ np.linalg.solve((x * w[:, None]).T @ x + pen, x.T @ (w * y.to_numpy())))
    return np.c_[out[0], out[1]]


# ------------------------------------------------------------------ features, always as of a freeze day
ALT = {"Atlante": 2240, "Atlas": 1566, "Atletico San Luis": 1864, "Club America": 2240, "Cruz Azul": 2240, "FC Juarez": 1137, "Guadalajara": 1566,
       "Leon": 1815, "Mazatlan": 10, "Monterrey": 540, "Necaxa": 1888, "Pachuca": 2400, "Puebla": 2135, "Queretaro": 1820,
       "Santos Laguna": 1120, "Tigres UANL": 540, "Tijuana": 20, "Toluca": 2660, "UNAM Pumas": 2240}
XY = {"Atlante": (19.4, -99.1), "Atlas": (20.7, -103.3), "Atletico San Luis": (22.2, -101), "Club America": (19.4, -99.1), "Cruz Azul": (19.4, -99.1), "FC Juarez": (31.7, -106.5),
      "Guadalajara": (20.7, -103.5), "Leon": (21.1, -101.7), "Mazatlan": (23.2, -106.4), "Monterrey": (25.7, -100.2), "Necaxa": (21.9, -102.3),
      "Pachuca": (20.1, -98.7), "Puebla": (19.1, -98.2), "Queretaro": (20.6, -100.4), "Santos Laguna": (25.6, -103.4), "Tigres UANL": (25.7, -100.3),
      "Tijuana": (32.5, -117), "Toluca": (19.3, -99.7), "UNAM Pumas": (19.3, -99.2)}
PURE_BEST = dict(xi=.0015, blend=.5, lam=3., lookback=24, rho=.5, lam_home=None)
EXTRA = ["xg5", "xg10", "gd5", "gd10", "luck10", "over5", "over10", "rest", "knock", "early", "alt", "dist"]


def features(past, fx, day):
    """One row per fixture. Every column is home minus away unless it is about the match."""
    f = pd.DataFrame(index=fx.index); half = day - pd.DateOffset(months=24); past = past[past._day >= half]
    fit = poisson_fit(past, day, **PURE_BEST); l = np.full((len(fx), 2), np.nan) if fit is None else poisson_price(fit, fx)
    ok = np.isfinite(l).all(1); o = np.full((len(fx), 3), np.nan)
    if ok.any(): o[ok] = outcome(l[ok, 0], l[ok, 1])
    f["pure"] = logit(o[:, 0] / (o[:, 0] + o[:, 2])); f["pure_draw"] = logit(o[:, 1])
    m = market_rating(past, fx, day, **MARKET); f["mkt"], f["mkt_draw"] = m[:, 0], m[:, 1]
    # long form: one row per club per match
    dec = past.pure_h + past.pure_a; exp = 1.7 * logit(past.pure_h / dec) / 2          # expected goal difference, roughly
    xg = past.HxG - past.AxG; gd = past.HG - past.AG; over = .5 * xg + .5 * gd - exp
    L = pd.concat([pd.DataFrame(dict(club=c, day=past._day, xg=k * xg, gd=k * gd, over=k * over)) for c, k in ((past.Home, 1), (past.Away, -1))])
    L = L.sort_values("day", kind="stable"); t5 = L.groupby("club").tail(5).groupby("club")[["xg", "gd", "over"]].mean(); t10 = L.groupby("club").tail(10).groupby("club")[["xg", "gd", "over"]].mean()
    last = L.groupby("club").day.max(); d = lambda s: (fx.Home.map(s) - fx.Away.map(s)).astype(float).fillna(0).to_numpy()
    f["xg5"], f["xg10"], f["gd5"], f["gd10"] = d(t5.xg), d(t10.xg), d(t5.gd), d(t10.gd); f["luck10"] = f.gd10 - f.xg10
    f["over5"], f["over10"] = d(t5.over), d(t10.over)
    f["rest"] = d((day - last).dt.days.clip(upper=14)); r = pd.to_numeric(fx.Round, errors="coerce")
    f["knock"] = r.isna().astype(float); f["early"] = (r <= 4).astype(float)
    f["alt"] = (fx.Home.map(ALT) - fx.Away.map(ALT)).fillna(0) / 1000
    f["dist"] = [np.hypot(XY[h][0] - XY[a][0], (XY[h][1] - XY[a][1]) * .92) / 10 if h in XY and a in XY else 0. for h, a in zip(fx.Home, fx.Away)]
    f["tij"] = ((fx.Home == "Tijuana") | (fx.Away == "Tijuana")).astype(float)      # diagnostic only, not in EXTRA
    return f


class Learner:
    """Features for every past match as of 7 days before it, then a monthly walk-forward refit."""
    def __init__(self, lab):
        P = ["_day", "Season", "Round", "Home", "Away"]; h = lab.h; prod = lab.production(); rows = []
        for d, g in h.groupby("_day"):
            day = d - pd.Timedelta(days=7); past = h[h._day < day]
            if len(past) < 80: continue
            x = features(past, g[P], day); q = prod(past.copy(), g[P].copy(), day)
            x["prod"] = logit(q[:, 0] / (q[:, 0] + q[:, 2])); x["prod_draw"] = logit(q[:, 1]); rows.append(x)
        self.F = pd.concat(rows); self.prod = prod; j = h.loc[self.F.index]; self.day = j._day
        self.res = j.Res.map({"H": 0, "D": 1, "A": 2}); c = j.close_h / (j.close_h + j.close_a); good = j.close_margin <= .05
        self.y = logit(c).where(good); self.yd = logit(j.close_d).where(good); self.cache = {}

    def at(self, past, fx, day):
        if day not in self.cache:
            x = features(past, fx, day); q = self.prod(past.copy(), fx.copy(), day)
            x["prod"] = logit(q[:, 0] / (q[:, 0] + q[:, 2])); x["prod_draw"] = logit(q[:, 1]); self.cache[day] = x
        return self.cache[day]

    def model(self, *, target, kind, cols, base, draw, strength, decay=0., placebo=0, dcols=()):
        """Correct `base` (a share-logit column) using `cols`.
        target close: predict close logit minus base.  target result: multinomial / boosted on results.
        `strength`: ridge penalty per standardised column in units of matches; `draw`: the draw column, or "learn"."""
        store = {}; cols = list(cols); rng = np.random.default_rng(placebo)
        F = self.F.copy()
        if placebo:
            cl = [c for c in cols if c not in ("prod", "mkt", "pure")]; F[cl] = F[cl].to_numpy()[rng.permutation(len(F))]
        def ridge(X, y, w, pen):
            mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; P = np.diag(np.r_[np.full(X.shape[1], pen), 1e-9])
            b = np.linalg.solve((Z * w[:, None]).T @ Z + P, Z.T @ (w * y)); return lambda V: np.c_[(V - mu) / sd, np.ones(len(V))] @ b
        def fit(start):
            tr = F[(self.day < start).to_numpy()]; y = (self.y - F[base]).loc[tr.index] if target == "close" else self.res.loc[tr.index]
            ok = np.isfinite(tr[cols + [base, "prod_draw"]]).all(axis=1) & np.isfinite(y); tr, y = tr[ok], y[ok].to_numpy(float)
            if len(tr) < 80: return None
            w = np.exp(-decay * (start - self.day.loc[tr.index]).dt.days.to_numpy()); X = tr[cols].to_numpy(float)
            if kind == "hgb":
                from sklearn.ensemble import HistGradientBoostingRegressor as HB, HistGradientBoostingClassifier
                kw = dict(max_iter=60, learning_rate=.05, max_depth=2, min_samples_leaf=30, l2_regularization=strength, random_state=0)
            if kind == "hgb" and target == "result":
                X = np.c_[X, tr[base]]; m = HistGradientBoostingClassifier(**kw).fit(X, y.astype(int), sample_weight=w); return m.predict_proba, None
            if target == "result":      # home v away on decisive matches, offset = base, ridge logistic by Newton
                k = y != 1; Z0, yy, o, ww = X[k], (y[k] == 0) * 1., tr[base].to_numpy()[k], w[k]; mu, sd = Z0.mean(0), Z0.std(0) + 1e-9
                Z = np.c_[(Z0 - mu) / sd, np.ones(k.sum())]; b = np.zeros(Z.shape[1]); P = np.diag(np.r_[np.full(X.shape[1], strength), strength])
                for _ in range(15):
                    q = sig(o + Z @ b); b += np.linalg.solve((Z * (ww * q * (1 - q))[:, None]).T @ Z + P, Z.T @ (ww * (yy - q)) - P @ b)
                return (lambda V: np.c_[(V - mu) / sd, np.ones(len(V))] @ b), None
            g = ridge(X, y, w, strength) if kind == "ridge" else HB(**kw).fit(X, y, sample_weight=w).predict; dr = None
            if draw == "learn":      # draw logit: the pieces plus how lopsided the match is; always ridge 30
                D = tr[list(dcols)].to_numpy(float); D = np.c_[D, tr[base].to_numpy() ** 2]; dr = ridge(D, self.yd.loc[tr.index].to_numpy(), w, 30.)
            return g, dr
        def predict(past, fx, day):
            start = pd.Timestamp(day.year, day.month, 1); x = self.at(past, fx, day)
            if start not in store: store[start] = fit(start)
            out = np.full((len(fx), 3), np.nan); m = store[start]
            if m is None: return out
            X = x[cols].copy()
            if placebo: X[cl] = F[cl].to_numpy()[rng.integers(0, int((self.day < start).sum()), len(X))]
            X = X.to_numpy(float); ok = np.isfinite(np.c_[X, x[[base, "prod_draw"]]]).all(1)
            if not ok.any(): return out
            if kind == "hgb" and target == "result": out[ok] = m[0](np.c_[X, x[base]][ok]); return out
            s = sig(x[base].to_numpy()[ok] + m[0](X[ok]))
            d = sig(m[1](np.c_[x[list(dcols)], x[base] ** 2][ok])) if m[1] else sig(x["prod_draw" if draw == "learn" else draw].to_numpy()[ok])
            out[ok] = np.c_[(1 - d) * s, d, (1 - d) * (1 - s)]; return out
        return predict


def learned(lab, ln, name, **kw):
    c = dict(target="close", kind="ridge", cols=["prod"], base="prod", draw="prod_draw", strength=30., decay=0., placebo=0, dcols=[]) | kw
    return lab.score(ln.model(**c), track="t6", name=name, config={"features": "as of freeze", "refit": "monthly", "min_train": 80, "poisson": PURE_BEST, "market": MARKET, "hgb": "60 trees depth 2 lr .05 leaf 30" if c["kind"] == "hgb" else None, **c})


# ------------------------------------------------------------------ stages
def stage_prod(lab):
    for s in [dict(xi=.003), dict(xi=.005), dict(blend=.75), dict(blend=1.), dict(shrink=2), dict(shrink=12), dict(lookback=36), dict(lookback=12)]:
        c = {**dict(correction=False, xi=.0015, blend=.5, shrink=6, lookback=24), **s}
        lab.score(lab.production(**c), track="t6", name="prod-pure " + str(s), config=c)


def go(lab, name, **kw):
    s = kw.pop("stretch_by", 1.); c = {**PURE, **kw}
    return lab.score(poisson_model(s, **c), track="t6", name=name, config={"model": "ridge poisson", "stretch": s, **c})


def stage_pure(lab):
    go(lab, "P ridge3")
    go(lab, "P ridge1", lam=1.)
    go(lab, "P ridge3 clubhome5", lam_home=5.)
    go(lab, "P ridge3 rho.7", rho=.7)
    go(lab, "P ridge3 blend.8", blend=.8)
    go(lab, "P ridge3 stretch1.2", stretch_by=1.2)


def stage_pure2(lab):
    go(lab, "P rho.5", rho=.5)
    go(lab, "P rho.3", rho=.3)
    go(lab, "P rho.5 ridge1.5", rho=.5, lam=1.5)
    go(lab, "P rho.5 blend.8", rho=.5, blend=.8)


def stage_learn(lab):
    ln = Learner(lab); print("features", len(ln.F), ln.F.describe().T[["count", "mean", "std"]].round(2).to_string())
    learned(lab, ln, "R close prod+mkt+pure", cols=["prod", "mkt", "pure"])
    learned(lab, ln, "R close all", cols=["prod", "mkt", "pure"] + EXTRA)
    learned(lab, ln, "R close all PLACEBO", cols=["prod", "mkt", "pure"] + EXTRA, placebo=1)
    learned(lab, ln, "R close trio, draw learned", cols=["prod", "mkt", "pure"], draw="learn", dcols=["prod_draw", "mkt_draw", "pure_draw"])
    learned(lab, ln, "HGB close all", kind="hgb", cols=["prod", "mkt", "pure"] + EXTRA, strength=20.)
    learned(lab, ln, "Logit results, pure+extras", target="result", base="pure", cols=["pure"] + EXTRA, strength=30., draw="pure_draw")
    learned(lab, ln, "HGB results, pure+extras", target="result", kind="hgb", base="pure", cols=EXTRA, strength=20., draw="pure_draw")


FORM = ["xg5", "xg10", "gd5", "gd10", "luck10", "over5", "over10"]
CONTEXT = ["rest", "knock", "early", "alt", "dist"]
TRIO = ["prod", "mkt", "pure"]
DRAW = dict(draw="learn", dcols=["prod_draw", "mkt_draw", "pure_draw"])


def stage_learn2(lab):
    ln = Learner(lab)
    learned(lab, ln, "R form, draw", cols=TRIO + FORM, **DRAW)
    learned(lab, ln, "R context, draw", cols=TRIO + CONTEXT, **DRAW)
    learned(lab, ln, "R all, draw", cols=TRIO + EXTRA, **DRAW)
    learned(lab, ln, "R all, draw, ridge10", cols=TRIO + EXTRA, strength=10., **DRAW)
    learned(lab, ln, "R all, draw, ridge100", cols=TRIO + EXTRA, strength=100., **DRAW)
    learned(lab, ln, "HGB all, draw", kind="hgb", cols=TRIO + EXTRA, strength=20., **DRAW)


def stage_pure3(lab):
    go(lab, "P rho.5 ridge.75", rho=.5, lam=.75)
    go(lab, "P rho.6 ridge1.5", rho=.6, lam=1.5)
    go(lab, "P rho.5 ridge1.5 xi0", rho=.5, lam=1.5, xi=0.)


SMALL = ["xg10", "gd10", "knock", "alt", "dist"]
BEST = dict(target="close", kind="ridge", cols=TRIO + SMALL, base="prod", strength=30., decay=0., placebo=0, **DRAW)


def pure(lab):
    """No market data: ridge Poisson, last-tournament results halved in weight at each new tournament."""
    return poisson_model(1., xi=.0015, blend=.5, lam=1.5, lookback=24, rho=.5, lam_home=None)


def best(lab):
    """Production plus a ridge correction learned on past closes."""
    return Learner(lab).model(**BEST)


def stage_learn3(lab):
    ln = Learner(lab)
    learned(lab, ln, "R all PLACEBO, draw", cols=TRIO + EXTRA, placebo=2, **DRAW)
    learned(lab, ln, "R small five, draw", cols=TRIO + SMALL, **DRAW)
    learned(lab, ln, "R form+knock, draw", cols=TRIO + FORM + ["knock"], **DRAW)
    learned(lab, ln, "R all, draw, decay.003", cols=TRIO + EXTRA, decay=.003, **DRAW)


def stage_learn4(lab):
    ln = Learner(lab)
    learned(lab, ln, "R small, no dist, draw", cols=TRIO + ["xg10", "gd10", "knock", "alt"], **DRAW)
    learned(lab, ln, "R small, Tijuana flag for dist", cols=TRIO + ["xg10", "gd10", "knock", "alt", "tij"], **DRAW)


def stage_check(lab):
    """Unscored: what drives the gain, and whether anything after the freeze can leak in."""
    ln = Learner(lab); P = lab.run(ln.model(**BEST)).copy(); bad = ~np.isfinite(P).all(1); print("falls back to production on", bad.sum(), "last", lab.T.freeze[bad].max()); P[bad] = lab.base[bad]; F = ln.F.join(ln.y.rename("y")).dropna(); X = F[BEST["cols"]]
    Z = np.c_[(X - X.mean()) / X.std(), np.ones(len(X))]; b = np.linalg.solve(Z.T @ Z + np.diag([30.] * X.shape[1] + [0]), Z.T @ (F.y - F["prod"]))
    print("ridge coefficients per sd:", dict(zip(list(X) + ["const"], b.round(3))))
    m = lab.metrics(P); print("best()", m["kl"], m["diff"], m["ci"], m["by_tournament"], m["logloss_diff"], m["logloss_ci"])
    k = pd.to_numeric(lab.T.Round, errors='coerce').notna().to_numpy(); tj = ((lab.T.Home == 'Tijuana') | (lab.T.Away == 'Tijuana')).to_numpy()
    C = lab.T[["close_h", "close_d", "close_a"]].to_numpy(); ok = np.isfinite(C).all(1) & (lab.T.close_margin <= .05).to_numpy()
    d = (C * np.log(lab.base / P)).sum(1) * 1000
    print("diff regular", d[ok & k].mean(), (ok & k).sum(), "| knockout", d[ok & ~k].mean(), (ok & ~k).sum())
    print("diff Tijuana matches", d[ok & tj].mean(), (ok & tj).sum(), "| others", d[ok & ~tj].mean(), (ok & ~tj).sum())
    Q = lab.run(pure(lab)); print("pure()", lab.metrics(Q)["kl"], lab.metrics(Q)["by_tournament"], "logloss ci", lab.metrics(Q)["logloss_ci"])
    cut = pd.Timestamp("2025-03-01"); early = (lab.T.freeze <= cut).to_numpy(); late = lab.h._day >= cut; n = late.sum(); r = np.random.default_rng(0)
    for c in ("HG", "AG", "HxG", "AxG"): lab.h[c] = lab.h[c].astype(float); lab.h.loc[late, c] = r.random(n) * 6
    z = r.dirichlet([3, 3, 3], n); lab.h.loc[late, ["close_h", "close_d", "close_a"]] = z; lab.h.loc[late, ["pinnacle_close_h", "pinnacle_close_d", "pinnacle_close_a"]] = 1 / z / 1.02
    lab.h.loc[late, ["pure_h", "pure_d", "pure_a"]] = r.dirichlet([3, 3, 3], n); lab.h.loc[late, "Res"] = r.choice(list("HDA"), n)
    for nm, f, B in (("best", best(lab), P), ("pure", pure(lab), Q)):
        e = np.abs(lab.run(f) - B); print("leak check", nm, "before cut", np.nanmax(e[early]), "after", np.nanmax(e[~early]))


if __name__ == "__main__":
    from lab import Lab
    L = Lab()
    for s in sys.argv[1:]: globals()["stage_" + s](L)
