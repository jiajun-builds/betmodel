#!/usr/bin/env python3
"""The shipped model against Pinnacle's opening odds, by the plan beside this file.

    PYTHONPATH=src python research/model_vs_pinnacle/compare.py price ligamx|csl    (slow, cached in $OUT)
    PYTHONPATH=src python research/model_vs_pinnacle/compare.py                     (scores what is cached)
"""
import dataclasses, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "soft_book_score"))
from score import *  # noqa: E402,F403  (kl, devig, triple, collapse_opens; also chdirs to the repo)
from scipy.optimize import minimize_scalar  # noqa: E402
from betmodel.models.ensemble import Ensemble  # noqa: E402

CACHE = os.environ.get("OUT", HERE)
WEEK = pd.Timedelta(days=7)
DRAWS = 4000


def price(league):
    t, cfg = time.time(), load_league(league)
    ens = load_league("ligamx").model.ensemble
    aux = ()
    if league == "csl":        # as in the D63 proof: the same settings on a league they never saw
        ens = dataclasses.replace(ens, enabled=True, locations={}, correction=dataclasses.replace(ens.correction, max_close_margin=.10))
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, ensemble=ens)); aux = auxiliary.load_enabled("csl", cfg)
    E = Ensemble(pd.read_csv(paths.for_league(league).matches_csv, low_memory=False), cfg, aux)
    opens, rows = collapse_opens(league, cfg), []
    for _, r in E.history[E.history._day >= "2024-03-01"].iterrows():
        ko = pd.to_datetime(r.get("kickoff_utc"), utc=True, errors="coerce")
        rec = opens.get((r.Home, r.Away, local_matchday(ko.to_pydatetime(), cfg.timezone), "pinnacle")) if pd.notna(ko) else None
        o = (rec["home_odds"], rec["draw_odds"], rec["away_odds"]) if rec else triple(r, "pinnacle", "open")
        if not o or r.Season in ("Clausura 2024", "Apertura 2024"):   # 4 stray rows, not a sample
            continue
        at = rec["captured_at"].tz_convert(cfg.timezone).tz_localize(None).normalize() if rec else r._day - WEEK
        rows.append(dict(league=league, season=str(r.Season), day=r._day, freeze=min(at, r._day), Home=r.Home, Away=r.Away, Round=r.Round,
                         proof=(rec or {}).get("proof", "archive") or "none", lead=(r._day - at).days, res="HDA".index(r.Res),
                         **{f"o{i}": v for i, v in enumerate(o)}, **{f"c{i}": r[f"close_{x}"] for i, x in enumerate("hda")}, margin=r.close_margin))
    T = pd.DataFrame(rows)
    for tag, col in (("m", "freeze"), ("d", "day")):
        new, old = (np.full((len(T), 3), np.nan) for _ in range(2))
        for day, ix in T.groupby(col).indices.items():
            fx = T.iloc[ix][["Home", "Away", "Round"]].reset_index(drop=True)
            new[ix] = E.price(fx, pd.Timestamp(day))
            if tag == "m": old[ix] = E.production(fx, pd.Timestamp(day))
        for i in range(3):
            T[f"{tag}{i}"] = new[:, i]
            if tag == "m": T[f"p{i}"] = old[:, i]
    T.to_pickle(f"{CACHE}/mvp_{league}.pkl"); print(league, len(T), "matches with an opener", f"{time.time()-t:.0f}s")


def arr(T, c): return T[[f"{c}{i}" for i in range(3)]].to_numpy(float)
def ll(P, r): return -np.log(P[np.arange(len(r)), r])
def brier(P, r): return ((P - np.eye(3)[r]) ** 2).sum(1)


def weeks(T):
    """Resampling counts, one row a draw: whole match weeks drawn with replacement, within league."""
    key = T.league + T.day.dt.to_period("W").astype(str); code, names = pd.factorize(key); rng = np.random.default_rng(0)
    lg = pd.Series(T.league.to_numpy()).groupby(code).first().to_numpy(); out = np.zeros((DRAWS, len(names)))
    for x in np.unique(lg):
        i = np.flatnonzero(lg == x); out[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), DRAWS)
    return out[:, code]


def ci(d, W): v = (W @ d) / W.sum(1); return np.percentile(v, [2.5, 97.5]), v.std()


def line(name, a, b, W, f="+.4f"):
    d = a - b; (lo, hi), se = ci(d, W); s = "MODEL better" if hi < 0 else "PINNACLE better" if lo > 0 else "not separated"
    print(f"  {name:36} n{len(d):4d}  model {a.mean():{f[1:]}}  opener {b.mean():{f[1:]}}  diff {d.mean():{f}} [{lo:{f}}, {hi:{f}}]  closer on {(d < 0).mean():.0%}  {s}")
    return se


def mix(P, Q, r, w=1.0):
    """The weight on P that best explains the results in P^w x Q^(1-w)."""
    def cost(k):
        z = k * np.log(P) + (1 - k) * np.log(Q); return (w * (np.log(np.exp(z).sum(1)) - z[np.arange(len(r)), r])).sum()
    return minimize_scalar(cost, bounds=(-3, 4), method="bounded").x


def score():
    T = pd.concat([pd.read_pickle(f"{CACHE}/mvp_{l}.pkl") for l in ("ligamx", "csl")], ignore_index=True)
    for i, v in enumerate(np.array([devig(tuple(o)) for o in arr(T, "o")]).T): T[f"q{i}"] = v
    print("openers", T.groupby("league").size().to_dict(), "| model cannot price", T[~np.isfinite(arr(T, "m")).all(1)].groupby("league").size().to_dict())
    T = T[np.isfinite(arr(T, "m")).all(1) & np.isfinite(arr(T, "d")).all(1)].reset_index(drop=True)
    for l, g in T.groupby("league"): print(f"  {l}: {len(g)} scored, {g.day.min().date()} to {g.day.max().date()}, proof {g.proof.value_counts().to_dict()}, median lead {g.lead.median():.0f}d")
    sets = {"Liga MX": T[T.league == "ligamx"], "CSL": T[T.league == "csl"], "both": T}
    for n, g in sets.items():
        g = g.reset_index(drop=True); W, r = weeks(g), g.res.to_numpy(); M, Q, D, O = (arr(g, c) for c in "mqdp"); raw = 1 / arr(g, "o"); mult = raw / raw.sum(1, keepdims=True)
        print(f"\n=== {n} ===\n1. RESULTS, log loss"); se = line("PRIMARY", ll(M, r), ll(Q, r), W)
        print(f"     smallest true gap this sample would catch 8 times in 10: {2.8*se:.4f}")
        line("Brier", brier(M, r), brier(Q, r), W); line("opener no-vig multiplicative", ll(M, r), ll(mult, r), W); line("model priced on match day", ll(D, r), ll(Q, r), W)
        line("old model", ll(O, r), ll(Q, r), W)
        base = np.tile(np.bincount(r, minlength=3) / len(r), (len(r), 1)); C = arr(g, "c"); has = np.isfinite(C).all(1) & (g.margin <= .10).to_numpy()
        print(f"     yardsticks: plain league rates {ll(base, r).mean():.4f} | on the {has.sum()} with a close: close {ll(C[has], r[has]).mean():.4f}, opener {ll(Q[has], r[has]).mean():.4f}, model {ll(M[has], r[has]).mean():.4f}")
        if n != "both":
            for s, k in g.groupby("season").indices.items(): line(f"  {s}", ll(M[k], r[k]), ll(Q[k], r[k]), W[:, k])
        ob = (g.proof == "observed").to_numpy()
        if ob.sum() > 30: line("  observed openers only", ll(M[ob], r[ob]), ll(Q[ob], r[ob]), W[:, ob])
        w = mix(M, Q, r); bs = [mix(M, Q, r, x) for x in W[:400]]; lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"2. BEST MIX on results: {w:.2f} model, {1-w:.2f} opener; model weight 95% [{lo:.2f}, {hi:.2f}]")
        k = lambda P: np.array([kl(c, p) for c, p in zip(C[has], P[has])])
        print("3. DISTANCE TO THE CLOSE, KL x1000"); line("model v opener", k(M), k(Q), W[:, has], "+.2f"); line("match day v opener", k(D), k(Q), W[:, has], "+.2f")
        z = np.exp(.38 * np.log(M) + .62 * np.log(Q)); z /= z.sum(1, keepdims=True); line("0.38 model, 0.62 opener v opener", k(z), k(Q), W[:, has], "+.2f")
        print("4. WHERE THEY DISAGREE: the side the model lifts most above the opener")
        i = np.arange(len(r)); s = (M / Q).argmax(1); gap = M[i, s] / Q[i, s] - 1; hit = (r == s).astype(float); qq, mm = Q[i, s], M[i, s]
        for a, b in ((0, .05), (.05, .10), (.10, .20), (.20, 9), (.10, 9)):
            j = (gap > a) & (gap <= b)
            if j.sum() < 8: continue
            (lo, hi), _ = ci(hit[j] - qq[j], W[:, j]) if (W[:, j].sum(1) > 0).all() else ((np.nan, np.nan), 0)
            h = j & has; clv = f"{(C[h, s[h]] / Q[h, s[h]] - 1).mean():+.1%}" if h.any() else "-"
            print(f"     model {a:.0%}-{b:.0%} higher".replace("900%", "up") + f"  n{j.sum():4d}  opener said {qq[j].mean():.3f}  model said {mm[j].mean():.3f}  happened {hit[j].mean():.3f}"
                  f"  happened minus opener {(hit[j]-qq[j]).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  close moved toward the model by {clv}")


if __name__ == "__main__":
    price(sys.argv[2]) if sys.argv[1:2] == ["price"] else score()
