"""Track t1: how should the club correction work? See BRIEF.md.

One ridge engine, `corrected(lab, **settings)`, covers every variant. Settings:
  xi, lam, window   day decay, club ridge, months (production .008, 2, 18)
  carry             extra weight factor per tournament boundary between a residual and the match priced
  slope_lam         None = slope on the pure logit fixed at 1; else ridge pulling the fitted slope to 1
  home_lam          None = one offset per club; else ridge on a second, home-only offset per club
  clip / huber      residual cap in logits, before the fit / Huber threshold, 5 reweighting rounds
  w_margin          drop residuals whose close had a margin above this
  draw              None, "league" (one shift of logit draw) or "club" (that plus g_home + g_away)
  draw_xi, draw_lam, draw_slope_lam   the same roles for the draw equation
"""
import sys
import numpy as np, pandas as pd

PROD = dict(xi=.008, lam=2., window=18, carry=1., slope_lam=None, home_lam=None, clip=None, huber=None, w_margin=None,
            draw=None, draw_xi=.008, draw_lam=2., draw_slope_lam=None)
MIN_HISTORY = 30
logit = lambda p: np.log(p / (1 - p)); sig = lambda x: 1 / (1 + np.exp(-x))


def ridge(X, y, w, pen, huber=None):
    v = w
    for _ in range(6 if huber else 1):
        b = np.linalg.solve((X * v[:, None]).T @ X + np.diag(pen), (X * v[:, None]).T @ y)
        if huber: v = w * np.minimum(1, huber / np.maximum(np.abs(y - X @ b), 1e-9))
    return b


def raw_prices(lab):
    """Pure model at the freeze day, cached: it does not depend on the correction."""
    if not hasattr(lab, "_t1"): lab._t1 = (lab.production(correction=False), {})
    f, seen = lab._t1
    def get(past, fixtures, day):
        key = (day, tuple(fixtures.index))
        if key not in seen: seen[key] = f(past, fixtures, day)
        return seen[key]
    return get


def corrected(lab, **kw):
    assert set(kw) <= set(PROD), kw
    c = {**PROD, **kw}; raw = raw_prices(lab)
    def one(past, fx, day, P, season):
        u = past[(past._day < day) & (past._day >= day - pd.DateOffset(months=c["window"])) & past.pure_h.notna() & past.close_h.notna()]
        if c["w_margin"]: u = u[u.close_margin <= c["w_margin"]]
        if len(u) < MIN_HISTORY: return P
        order = list(pd.unique(past.sort_values("_day").Season)); order += [season] * (season not in order)
        back = np.maximum(order.index(season) - u.Season.map(order.index).to_numpy(), 0)
        age = (day - u._day).dt.days.to_numpy(float); decay = lambda xi: np.exp(-xi * age) * c["carry"] ** back
        teams = sorted(set(u.Home) | set(u.Away)); n = len(teams); ix = {t: i for i, t in enumerate(teams)}
        def onehot(col):
            Z = np.zeros((len(col), n))
            for k, t in enumerate(col):
                if t in ix: Z[k, ix[t]] = 1
            return Z
        H, A, h, a = onehot(u.Home), onehot(u.Away), onehot(fx.Home), onehot(fx.Away)
        # home/away split
        x, z = logit(u.pure_h / (u.pure_h + u.pure_a)).to_numpy(), logit(P[:, 0] / (P[:, 0] + P[:, 2]))
        y = logit(u.close_h / (u.close_h + u.close_a)).to_numpy() - x
        if c["clip"]: y = np.clip(y, -c["clip"], c["clip"])
        X, Z, pen = [np.ones((len(u), 1)), H - A], [np.ones((len(fx), 1)), h - a], [0.] + [c["lam"]] * n
        if c["slope_lam"] is not None: X.append(x[:, None]); Z.append(z[:, None]); pen += [c["slope_lam"]]
        if c["home_lam"] is not None: X.append(H); Z.append(h); pen += [c["home_lam"]] * n
        share = sig(z + np.hstack(Z) @ ridge(np.hstack(X), y, decay(c["xi"]), np.array(pen), c["huber"]))
        d = P[:, 1]
        if c["draw"]:
            x, z = logit(u.pure_d).to_numpy(), logit(d); y = logit(u.close_d).to_numpy() - x
            X, Z, pen = [np.ones((len(u), 1))], [np.ones((len(fx), 1))], [0.]
            if c["draw"] == "club": X.append(H + A); Z.append(h + a); pen += [c["draw_lam"]] * n
            if c["draw_slope_lam"] is not None:
                m = x.mean(); X.append(x[:, None] - m); Z.append(z[:, None] - m); pen += [c["draw_slope_lam"]]
            d = sig(z + np.hstack(Z) @ ridge(np.hstack(X), y, decay(c["draw_xi"]), np.array(pen), c["huber"]))
        return np.column_stack([(1 - d) * share, d, (1 - d) * (1 - share)])
    def predict(past, fixtures, day):
        P = np.array(raw(past, fixtures, day)); out = np.full_like(P, np.nan); ok = np.isfinite(P).all(1)
        for s in pd.unique(fixtures.Season):
            m = ok & (fixtures.Season == s).to_numpy()
            if m.any(): out[m] = one(past, fixtures[m], day, P[m], s)
        return out
    return predict


def go(lab, name, **kw):
    return lab.score(corrected(lab, **kw), track="t1", name=name, config={**PROD, **kw})


def stage1(lab):
    P, _ = go(lab, "replica of production"); print("max gap to production", np.nanmax(np.abs(P - lab.base)))
    print(lab.h.groupby("Season", sort=False).agg(n=("_day", "size"), first=("_day", "min"), closes=("close_h", "count")).to_string())
    for xi in (.004, .008, .014, .02):
        for lam in (1., 2., 4.):
            if (xi, lam) != (.008, 2.): go(lab, f"xi{xi} lam{lam}", xi=xi, lam=lam)
    for w in (12, 30): go(lab, f"window{w}", window=w)
    for r, xi in ((.5, .008), (.5, .004), (.25, .004)): go(lab, f"carry{r} xi{xi}", carry=r, xi=xi)


def stage2(lab):
    go(lab, "draw league", draw="league")
    for l in (2., 8.): go(lab, f"draw club lam{l}", draw="club", draw_lam=l)
    go(lab, "draw club lam8 slope", draw="club", draw_lam=8., draw_slope_lam=1.)
    for l in (2., 8.): go(lab, f"home extra lam{l}", home_lam=l)
    go(lab, "clip .5", clip=.5); go(lab, "huber .2", huber=.2); go(lab, "margin<=5%", w_margin=.05)
    for l in (0., 5.): go(lab, f"slope lam{l}", slope_lam=l)


def stage3(lab):
    for xi, l in ((.02, .5), (.03, .5), (.03, 1.)): go(lab, f"xi{xi} lam{l}", xi=xi, lam=l)
    go(lab, "draw league slope", draw="league", draw_slope_lam=1.)
    D = dict(draw="club", draw_lam=8., draw_slope_lam=1.)
    go(lab, "xi.014 lam1 + draw", xi=.014, lam=1., **D)
    go(lab, "xi.02 lam1 + draw", xi=.02, lam=1., **D)
    go(lab, "xi.014 lam1 + draw + home8", xi=.014, lam=1., home_lam=8., **D)


# Recommended: faster decay and lighter ridge on the split, plus a draw correction with a fitted slope.
BEST = dict(xi=.014, lam=1., window=18, draw="club", draw_xi=.008, draw_lam=8., draw_slope_lam=1.)


def best(lab):
    return corrected(lab, **BEST)


def stage4(lab):
    B, _ = lab.run(best(lab)), None                     # already scored in stage3
    go(lab, "best, draw_xi.004", **{**BEST, "draw_xi": .004})
    go(lab, "best, draw_slope_lam10", **{**BEST, "draw_slope_lam": 10.})
    go(lab, "best, draw league", **{**BEST, "draw": "league"})
    go(lab, "best, home8 xi.02", **{**BEST, "home_lam": 8., "xi": .02})
    # paired comparisons of configurations already scored; nothing new is tried here
    for n, k in (("home8 xi.014", dict(home_lam=8.)), ("xi.02", dict(xi=.02)), ("draw league", dict(draw="league"))):
        m = lab.metrics(lab.run(corrected(lab, **{**BEST, **k})), ref=B); print("vs best:", n, round(m["diff"], 2), np.round(m["ci"], 2))
    m = lab.metrics(B); print("best", {k: m[k] for k in ("diff", "ci", "by_tournament", "logloss_diff", "logloss_ci", "n", "n_results", "bets")})


if __name__ == "__main__":
    from lab import Lab
    L = Lab()
    for s in sys.argv[1:]: globals()[s](L)
