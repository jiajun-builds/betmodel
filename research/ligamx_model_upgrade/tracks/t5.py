"""Track t5: one state-space (Kalman filter) rating model for Liga MX. See ../BRIEF.md.

State: one strength per club, plus home advantage (and, optionally, one draw/total level per club).
Unit "logit":   strength is in log(P home / P away). A past close is read directly; goal and xG
                differences are multiplied by `kappa` first. The draw is a curve in strength,
                logit(P draw) = a + b*y^2, fitted on past matches only.
Unit "poisson": strength is in goals. A past close is inverted to two Poisson means, giving a
                supremacy and a total; prediction maps both back through the 0-9 Poisson grid.
Freeze rule: only matches in `past` enter the state.
"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import expit, logit
from scipy.stats import poisson

BASE = dict(unit="logit", sd_close=.25, sd_xg=1.4, sd_goals=2.2, kappa=.9, q_day=.0004, jump_var=.03,
            keep=.90, prior_var=.5, home_prior_var=.05, home_q_day=.00002, total=False, use_close=True,
            sd_tclose=.12, sd_txg=1.3, sd_tgoals=1.7, tq_day=.00005, tjump_var=.005, tprior_var=.05, tkeep=.9,
            draw_link="close")
G = np.arange(10)


def grid(lh, la):
    m = np.outer(poisson.pmf(G, lh), poisson.pmf(G, la)); m /= m.sum()
    return np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()


_inv = {}
def invert(h, d, a):
    """Two Poisson means whose grid reproduces a no-vig close exactly (supremacy, total)."""
    key = (h, d, a)
    if key not in _inv:
        def sup(t):
            f = lambda s: np.subtract(*np.array(grid((t + s) / 2, (t - s) / 2))[[0, 2]]) - (h - a)
            return brentq(f, -t * .995, t * .995, xtol=1e-4)
        def f(t):
            s = sup(t); return grid((t + s) / 2, (t - s) / 2)[1] - d
        try: t = brentq(f, 1.2, 6.5, xtol=1e-3); _inv[key] = (sup(t), t)
        except ValueError: _inv[key] = None
    return _inv[key]


class Filter:
    """Gaussian state; `rows` maps a club to its slot. Rebuilt from `past` each freeze day unless extended."""
    def __init__(s, c, idx):
        s.c, s.ix, n = c, idx, len(idx); s.n = n
        # per component: clubs, league level seen by close, offsets of goals and xG from that level
        s.x = np.zeros(n + 3); s.P = np.diag([c["prior_var"]] * n + [c["home_prior_var"]] + [.02] * 2)
        s.x[n] = .4
        s.z = np.zeros(n + 3); s.Q = np.diag([c["tprior_var"]] * n + [.1, .1, .1]); s.z[n] = 2.6
        s.day = s.season = None; s.done = 0; s.log = []

    def advance(s, day, season):
        c, n = s.c, s.n
        if s.day is not None:
            dt = max((day - s.day).days, 0); i = np.arange(n)
            s.P[i, i] += c["q_day"] * dt; s.P[n, n] += c["home_q_day"] * dt
            s.Q[i, i] += c["tq_day"] * dt; s.Q[n, n] += .0001 * dt
            if season != s.season:
                for x, P, k, j in ((s.x, s.P, c["keep"], c["jump_var"]), (s.z, s.Q, c["tkeep"], c["tjump_var"])):
                    f = np.ones(n + 3); f[:n] = k; x[:n] = x[:n].mean() + k * (x[:n] - x[:n].mean())
                    P *= np.outer(f, f); P[i, i] += j
        s.day, s.season = day, season

    @staticmethod
    def read(x, P, a, y, r):
        Pa = P @ a; k = Pa / (a @ Pa + r); x += k * (y - a @ x); P -= np.outer(k, Pa)

    def rows(s, h, a, sign):
        v = np.zeros(s.n + 3); v[s.ix[h]] += 1; v[s.ix[a]] += sign; v[s.n] = 1; return v

    def step(s, r):
        c, n = s.c, s.n; s.advance(r.day, r.Season); v = s.rows(r.Home, r.Away, -1); w = s.rows(r.Home, r.Away, 1)
        s.log.append((v @ s.x, r.close_h, r.close_d, r.close_a, r.Res)); po = c["unit"] == "poisson"; k = 1. if po else c["kappa"]
        off = lambda u, j: u + np.eye(n + 3)[j]
        if c["use_close"] and np.isfinite(r.close_h):
            if po:
                m = invert(r.close_h, r.close_d, r.close_a)
                if m: s.read(s.x, s.P, v, m[0], c["sd_close"] ** 2); s.read(s.z, s.Q, w, m[1], c["sd_tclose"] ** 2)
            else: s.read(s.x, s.P, v, np.log(r.close_h / r.close_a), c["sd_close"] ** 2)
        for h, a, sd, st, j in ((r.HG, r.AG, c["sd_goals"], c["sd_tgoals"], n + 1), (r.HxG, r.AxG, c["sd_xg"], c["sd_txg"], n + 2)):
            if np.isfinite(h) and sd:
                # without closes the goals reading defines the level, so it carries no offset
                g = c["use_close"] or j == n + 2
                s.read(s.x, s.P, off(v, j) if g else v, k * (h - a), (k * sd) ** 2)
                if po: s.read(s.z, s.Q, off(w, j) if g else w, h + a, st ** 2)

    def predict(s, h, a, season):
        """Mean strength gap and total for a later match, with the boundary regression if it lies ahead."""
        n, x, z = s.n, s.x.copy(), s.z.copy()
        if season != s.season:
            x[:n] = x[:n].mean() + s.c["keep"] * (x[:n] - x[:n].mean()); z[:n] = z[:n].mean() + s.c["tkeep"] * (z[:n] - z[:n].mean())
        if not s.c["total"]: z[:n] = z[:n].mean()
        return s.rows(h, a, -1) @ x, s.rows(h, a, 1) @ z


def draw_curve(log, how):
    """logit(P draw) = a + b*y^2, from past closes, or from past results when no market data is allowed."""
    if how == "close":
        c = np.array([l[1:4] for l in log], float); c = c[np.isfinite(c).all(1)]
        y = np.log(c[:, 0] / c[:, 2]); X = np.c_[np.ones(len(y)), y ** 2]
        return np.linalg.lstsq(X, logit(c[:, 1]), rcond=None)[0]
    y = np.array([l[0] for l in log]) ; d = np.array([l[4] == "D" for l in log], float)
    def f(p):
        e = p[0] + p[1] * y ** 2
        return np.logaddexp(0, e).sum() - (d * e).sum() + 50 * (p[1] + .13) ** 2 * 10 + 10 * (p[0] + 1.) ** 2
    return minimize(f, [-1., -.13]).x


def make(lab=None, **over):
    """A candidate for lab.score. The filter is carried forward, so each past match is read once."""
    unknown = set(over) - set(BASE); assert not unknown, unknown
    c = {**BASE, **over}; mem = {}
    def predict(past, fixtures, day):
        assert (past._day < day).all()
        clubs = set(past.Home) | set(past.Away) | set(fixtures.Home) | set(fixtures.Away)
        f = mem.get("f"); ids = past.index.tolist()
        if f is None or not clubs <= set(f.ix) or mem["ids"] != ids[:len(mem["ids"])]:
            f = Filter(c, {t: i for i, t in enumerate(sorted(clubs))}); mem["ids"] = []
        for r in past.iloc[len(mem["ids"]):].rename(columns={"_day": "day"}).itertuples(): f.step(r)
        mem.update(f=f, ids=ids); out = []
        if c["unit"] == "logit": a, b = draw_curve(f.log, c["draw_link"])
        for r in fixtures.itertuples():
            y, t = f.predict(r.Home, r.Away, r.Season)
            if c["unit"] == "poisson":
                t = max(t, abs(y) + .3); out.append(grid((t + y) / 2, (t - y) / 2))
            else:
                d = expit(a + b * y * y); out.append(((1 - d) * expit(y), d, (1 - d) * expit(-y)))
        return np.array(out)
    predict.config = c
    return predict


def pool(p, q, w):
    """Log-linear pool: p^w * q^(1-w)."""
    m = np.exp(w * np.log(p) + (1 - w) * np.log(q)); return m / m.sum(1, keepdims=True)


BEST = dict(unit="logit", kappa=1.25, sd_close=.4, sd_xg=.7, sd_goals=1.6, keep=1., q_day=.0004, jump_var=.03)
PURE = dict(unit="logit", kappa=1.25, use_close=False, draw_link="results", sd_xg=.7, sd_goals=1.6, keep=1.,
            q_day=.0002, jump_var=.02, prior_var=.4)
POOL = .5


def alone(lab): return make(**BEST)
def pure(lab): return make(**PURE)


def best(lab):
    """Half the filter, half production, in log space."""
    k, prod = make(**BEST), lab.production()
    def predict(past, fixtures, day):
        q = k(past, fixtures, day); p = np.asarray(prod(past, fixtures, day), float)
        return np.where(np.isfinite(p), pool(q, p, POOL), q)
    return predict


if __name__ == "__main__":
    from lab import Lab
    lab = Lab(); run = lambda n, **o: lab.score(p := make(**o), track="t5", name=n, config=p.config)
    if sys.argv[1:] == ["1"]:
        run("base")
        run("close sd .15", sd_close=.15); run("close sd .40", sd_close=.40)
        run("drift x0.25", q_day=.0001); run("drift x4", q_day=.0016)
        run("no goals", sd_goals=None); run("no goals no xg", sd_goals=None, sd_xg=None)
        run("poisson no total", unit="poisson"); run("poisson total", unit="poisson", total=True)
        run("pure base", use_close=False, draw_link="results")
    if sys.argv[1:] == ["2"]:
        K = dict(kappa=1.25)
        run("k1.25", **K); run("k1.25 sd .4", sd_close=.4, **K); run("k1.25 sd .6", sd_close=.6, **K)
        run("k1.25 sd .4 jump0", sd_close=.4, jump_var=0., keep=1., **K); run("k1.25 sd .4 jump.08", sd_close=.4, jump_var=.08, **K)
        run("k1.25 sd .4 keep.8", sd_close=.4, keep=.8, **K)
        P = dict(use_close=False, draw_link="results", kappa=1.25)
        run("pure slow", q_day=.0001, jump_var=.01, prior_var=.15, **P)
        run("pure slower", q_day=.00003, jump_var=.003, prior_var=.15, **P)
        run("pure slower xg only", q_day=.00003, jump_var=.003, prior_var=.15, sd_goals=None, **P)
        p = make(sd_close=.4, **K); q = lab.run(p)
        for w in (.3, .5, .7): lab.score(pool(q, lab.base, w), track="t5", name=f"pool w={w}", config={**p.config, "pool_weight_kalman": w})
    if sys.argv[1:] == ["3"]:
        P = dict(use_close=False, draw_link="results", kappa=1.25, q_day=.0002, jump_var=.02, prior_var=.4)
        run("pure sd 1.0/1.6", sd_xg=1.0, sd_goals=1.6, **P)
        run("pure sd 0.7/1.6", sd_xg=.7, sd_goals=1.6, **P)
        run("pure sd 0.7/1.6 keep1", sd_xg=.7, sd_goals=1.6, **{**P, "keep": 1.})
        run("pure poisson", unit="poisson", sd_xg=.7, sd_goals=1.6, **P)
        K = dict(kappa=1.25, sd_close=.4, sd_goals=1.6)
        for n, o in (("fit xg1.0 g1.6", dict(sd_xg=1.0)), ("same, keep1 jump.03", dict(sd_xg=1.0, keep=1.)),
                     ("same, keep1 sd_close .3", dict(sd_xg=1.0, keep=1., sd_close=.3))):
            p = make(**{**K, **o}); q, _ = lab.score(p, track="t5", name=n, config=p.config)
            lab.score(pool(q, lab.base, .5), track="t5", name=n + " pool.5", config={**p.config, "pool_weight_kalman": .5})
    if sys.argv[1:] == ["4"]:
        K = dict(kappa=1.25, sd_close=.4, sd_goals=1.6, sd_xg=.7, keep=1.)
        p = make(**K); q, _ = lab.score(p, track="t5", name="xg.7 keep1", config=p.config)
        lab.score(pool(q, lab.base, .5), track="t5", name="xg.7 keep1 pool.5", config={**p.config, "pool_weight_kalman": .5})
        run("xg.7 keep1 close.6", **{**K, "sd_close": .6})
        run("xg1 keep1 poisson total", **{**K, "sd_xg": 1., "unit": "poisson", "total": True, "sd_close": .32})
        P = dict(use_close=False, draw_link="results", kappa=1.25, prior_var=.4, sd_goals=1.6, keep=1.)
        run("pure xg.5 keep1", sd_xg=.5, q_day=.0002, jump_var=.02, **P)
        run("pure xg.7 keep1 jump.06", sd_xg=.7, q_day=.0002, jump_var=.06, **P)
        run("pure xg.7 keep1 drift x3", sd_xg=.7, q_day=.0006, jump_var=.02, **P)
    if sys.argv[1:] == ["5"]:
        run("xg.5 keep1", **{**BEST, "sd_xg": .5})
        for n, f in (("best", best), ("alone", alone), ("pure", pure)):   # re-runs of logged configurations, not new ones
            m = lab.metrics(lab.run(f(lab))); print(n, m["kl"], m["diff"], m["ci"], m["by_tournament"], m["logloss_diff"], m["logloss_ci"])
        # truncation test: a fresh filter on one freeze day must equal the carried-forward one
        h = lab.h; T = lab.T; full = lab.run(alone(lab)); worst = 0
        for day in sorted(T.freeze.unique())[::12]:
            i = np.flatnonzero(T.freeze == day)
            from lab import PAST, FIX
            worst = max(worst, abs(alone(lab)(h.loc[h._day < day, PAST].copy(), T.iloc[i][FIX].copy(), pd.Timestamp(day)) - full[i]).max())
        print("fresh vs carried, largest gap", worst)
