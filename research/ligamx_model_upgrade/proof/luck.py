"""How much of the final model's gain is real, and how much is the luck of having picked it? Tunes nothing.

    python luck.py            everything (fills the cache first; output also goes to luck.txt)
    python luck.py cache      2024-25 predictions of every t5 / t6 configuration, the final model and placebos
    LIGAMX_HOLDOUT=1 python luck.py cache     the SAME final model on 2026, and nothing else

Never calls lab.score, so results/*.jsonl are only read. Differences are new minus production, KL x1000:
negative = the new model is closer to Pinnacle's no-vig close.
"""
import json, os, pickle, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE)
CACHE = os.environ.get("LUCK_CACHE", "/private/tmp/claude-501/s/889674410540/scratchpad/luck_cache"); os.makedirs(CACHE, exist_ok=True)
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, UP)
HOLD = os.environ.get("LIGAMX_HOLDOUT") == "1"
N_PERM = 12
TRACKS = ["t1", "t2", "t3", "t4", "t5", "t6"]
logs = lambda t: [json.loads(l) for l in open(f"{UP}/results/{t}.jsonl")]
path = lambda n: f"{CACHE}/{n}.pkl"


# ------------------------------------------------------------------ predictions (slow, cached)
def cached(name, f):
    if not os.path.exists(path(name)):
        t = time.time(); v = f(); pickle.dump(v, open(path(name) + ".tmp", "wb")); os.replace(path(name) + ".tmp", path(name)); print(f"  cached {name} {time.time() - t:.0f}s", flush=True)
    return pickle.load(open(path(name), "rb"))


def shuffled(rng, clubs):
    """A derangement: every club's history is handed to a different club."""
    while True:
        p = rng.permutation(len(clubs))
        if (p != np.arange(len(clubs))).all(): return dict(zip(clubs, np.array(clubs)[p]))


def build():
    from final import Lab, final, pool, t5, t6
    L = Lab(); keep = ["_day", "Season", "Round", "Home", "Away", "Res", "week", "freeze", "close_h", "close_d", "close_a", "close_margin"]
    fill = lambda P: np.where(np.isfinite(P).all(1)[:, None], P, L.base)
    tag = "2026" if HOLD else "2425"
    cached(f"T_{tag}", lambda: (L.T[keep].copy(), L.base, L.run(final(L))))
    m = L.metrics(pickle.load(open(path(f"T_{tag}"), "rb"))[2]); print(tag, "final", round(m["kl"], 2), "production", round(m["kl_production"], 2), "n", m["n"], "results", m["n_results"], flush=True)
    if HOLD: return
    def all5():
        out = {}
        for r in logs("t5"):
            c = dict(r["config"]); w = c.pop("pool_weight_kalman", None); P = fill(L.run(t5.make(**c))); out[r["name"]] = P if w is None else pool([P, L.base], [w, 1 - w])
        return out
    cached("t5", all5)
    ln = None
    def all6():
        nonlocal ln; ln = ln or t6.Learner(L); out = {}
        for r in logs("t6"):
            c = r["config"]
            if "target" in c: out[r["name"]] = fill(L.run(ln.model(**{k: c[k] for k in ("target", "kind", "cols", "base", "draw", "strength", "decay", "placebo", "dcols")})))
        return out
    cached("t6", all6)
    # placebos, 2024-25 only
    clubs = sorted(set(L.h.Home) | set(L.h.Away)); real = t6.features
    def swap(fx, m): x = fx.copy(); x["Home"] = x.Home.map(m); x["Away"] = x.Away.map(m); return x
    def placebo(seed):
        m = shuffled(np.random.default_rng(seed), clubs); a = t5.make(**t5.BEST)
        A = fill(L.run(lambda past, fx, day: a(past, swap(fx, m), day)))
        t6.features = lambda past, fx, day: real(past, swap(fx, m), day)
        try: B = fill(L.run(t6.Learner(L).model(**t6.BEST)))
        finally: t6.features = real
        return A, B
    for s in range(N_PERM): cached(f"placebo{s}", lambda: placebo(s))
    def flat():
        """No club information at all: the filter's home advantage and draw curve, every club equal."""
        a = t5.make(**t5.BEST)
        def f(past, fx, day):
            r = np.mean([np.log(np.clip(a(past, fx.assign(Home=h, Away=c), day), 1e-9, 1)) for h, c in zip(clubs, clubs[1:] + clubs[:1])], 0); r = np.exp(r)
            return r / r.sum(1, keepdims=True)
        return fill(L.run(f))
    cached("flat", flat)
    def recal():
        nonlocal ln; ln = ln or t6.Learner(L)      # production restated: its own level, slope and draw, learned; no new inputs
        return fill(L.run(ln.model(**{**t6.BEST, "cols": ["prod"], "dcols": ["prod_draw"]})))
    cached("recal", recal)


# ------------------------------------------------------------------ statistics
def norm(P): P = np.clip(P, 1e-6, 1); return P / P.sum(1, keepdims=True)
def pool2(a, b): z = np.sqrt(norm(a) * norm(b)); return z / z.sum(1, keepdims=True)


class Sample:
    def __init__(s, *tags):
        z = [pickle.load(open(path(f"T_{t}"), "rb")) for t in tags]; s.T = pd.concat([x[0] for x in z]); s.base = norm(np.vstack([x[1] for x in z])); s.new = norm(np.vstack([np.where(np.isfinite(x[2]).all(1)[:, None], x[2], x[1]) for x in z]))
        s.C = s.T[["close_h", "close_d", "close_a"]].to_numpy(float); s.ok = np.isfinite(s.C).all(1) & (s.T.close_margin.to_numpy() <= .05)
        s.month = s.T._day.dt.to_period("M").astype(str).to_numpy(); s.week = s.T.week.to_numpy(); s.season = s.T.Season.to_numpy(); s.r = s.T.Res.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    def kl(s, P): return 1000 * (s.C[s.ok] * np.log(s.C[s.ok] / norm(P)[s.ok])).sum(1)
    def d(s, P=None): return s.kl(s.new if P is None else P) - s.kl(s.base)
    def ll(s, P): return -np.log(norm(P)[np.arange(len(s.r)), s.r])


def groups(x, g): return pd.DataFrame(dict(x=np.asarray(x, float), g=g)).groupby("g").x.agg(["sum", "size"]).to_numpy(float)
def draws(x, g, n=20000, seed=1):
    G = groups(x, g); i = np.random.default_rng(seed).integers(0, len(G), (n, len(G))); return G[i, 0].sum(1) / G[i, 1].sum(1)
def clustered_se(x, g):
    G = groups(x, g); m = G[:, 0].sum() / G[:, 1].sum(); k = len(G); return np.sqrt(k / (k - 1) * ((G[:, 0] - m * G[:, 1]) ** 2).sum()) / G[:, 1].sum(), k
def flip(x, g, n=20000, seed=2):
    G = groups(x, g)[:, 0]; s = np.random.default_rng(seed).choice([-1., 1.], (n, len(G))) @ G; return (1 + (np.abs(s) >= abs(G.sum()) - 1e-12).sum()) / (n + 1)
ci = lambda b: "[%+.2f, %+.2f]" % tuple(np.percentile(b, [2.5, 97.5]))


def main():
    S = Sample("2425"); H = Sample("2026"); A = Sample("2425", "2026"); seas = list(pd.unique(S.season)); so = S.season[S.ok]; cnt = np.array([(so == x).sum() for x in seas])
    print(f"check: final {S.kl(S.new).mean():.2f} v production {S.kl(S.base).mean():.2f} on {S.ok.sum()} | 2026 {H.kl(H.new).mean():.2f} v {H.kl(H.base).mean():.2f} on {H.ok.sum()}")
    print("closes per tournament", dict(zip(seas, cnt.tolist())))

    print("\n1. SELECTION BIAS IN THE TRACKS, from results/*.jsonl. Best on three tournaments, read on the fourth.")
    def loto(D):
        """D: configurations x tournaments. Match-weighted, as the reported mean is."""
        naive = (D @ cnt / cnt.sum()).min(); out, picks = [], []
        for k in range(4):
            o = np.arange(4) != k; i = (D[:, o] @ cnt[o] / cnt[o].sum()).argmin(); out.append(D[i, k]); picks.append(i)
        return naive, float(np.dot(out, cnt) / cnt.sum()), out, picks
    tab = {t: logs(t) for t in TRACKS}; tab["overall"] = [r for t in TRACKS for r in tab[t]]
    for t, R in tab.items():
        n, h, o, p = loto(np.array([[r["by_tournament"][x] for x in seas] for r in R]))
        print(f"  {t:8} {len(R):3d} configs  naive best {n:+.2f}  held out {h:+.2f}  flattered by {h - n:+.2f}  {np.round(o, 2)}  picks: {', '.join(dict.fromkeys(R[i]['name'] for i in p))}")

    print("\n2. THE FINAL PROCEDURE: best t5 and best t6 on three tournaments, their equal log pool on the fourth.")
    P5, P6 = (pickle.load(open(path(t), "rb")) for t in ("t5", "t6")); err = 0
    for t, P in (("t5", P5), ("t6", P6)):
        for r in logs(t):
            if r["name"] in P: err = max(err, abs(S.d(P[r["name"]]).mean() - r["diff"]))
    print(f"  {len(P5)} t5 and {len(P6)} learned t6 configurations re-run; largest gap to the logged difference {err:.4f}")
    n5, n6 = list(P5), list(P6); d5 = np.array([S.d(P5[k]) for k in n5]); d6 = np.array([S.d(P6[k]) for k in n6]); held = np.zeros(S.ok.sum())
    pd_ = np.array([[S.d(pool2(P5[a], P6[b])) for b in n6] for a in n5])      # every pairing, per match
    for x in seas:
        o = so != x; i, j = d5[:, o].mean(1).argmin(), d6[:, o].mean(1).argmin(); held[~o] = pd_[i, j][~o]
        print(f"  {x:15} t5 '{n5[i]}' + t6 '{n6[j]}': held out {held[~o].mean():+.2f}  (the final model there {S.d()[~o].mean():+.2f})")
    i, j = d5.mean(1).argmin(), d6.mean(1).argmin()
    print(f"  same rule picked and read on all four: {pd_[i, j].mean():+.2f} | held out: {held.mean():+.2f} {ci(draws(held, S.week[S.ok]))} | the model actually chosen, naive: {S.d().mean():+.2f}")
    w = S.week[S.ok]; u, inv = np.unique(w, return_inverse=True); rng = np.random.default_rng(3); gap, oob = [], []
    W5 = np.array([np.bincount(inv, r) for r in d5]); W6 = np.array([np.bincount(inv, r) for r in d6]); WP = np.array([[np.bincount(inv, r) for r in q] for q in pd_]); nw = np.bincount(inv)
    for _ in range(4000):
        c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)); z = c == 0; i, j = (W5 @ c).argmin(), (W6 @ c).argmin(); a, b = WP[i, j] @ c / (nw @ c), WP[i, j][z].sum() / nw[z].sum(); gap.append(b - a); oob.append(b)
    print(f"  week bootstrap, 4000 times: pick on the drawn weeks, read on the weeks left out: {np.mean(oob):+.2f}, flattered by {np.mean(gap):+.2f}")
    print("  NOT removed: ideas and later grids were shaped after seeing all four tournaments, and the pool itself was one of 7.")

    print("\n3. SIGNIFICANCE")
    for n, s in (("2024-25", S), ("2026", H), ("2024-26", A)):
        d = s.d(); wk, mo = s.week[s.ok], s.month[s.ok]; bw, bm = draws(d, wk), draws(d, mo); G = groups(d, wk); M = groups(d, mo); sw, kw = clustered_se(d, wk); sm, km = clustered_se(d, mo)
        print(f"  {n:8} {d.mean():+.2f} on {len(d)}  week {ci(bw)}  month {ci(bm)}  weeks won {(G[:, 0] < 0).sum()}/{len(G)} ({(G[:, 0] < 0).mean():.0%})  months won {(M[:, 0] < 0).sum()}/{len(M)}  matches won {(d < 0).mean():.0%}"
              f"  sign-flip p week {flip(d, wk):.4f} month {flip(d, mo):.4f}  chance true diff < 0: bootstrap week {(bw < 0).mean():.1%} month {(bm < 0).mean():.1%}, t week {stats.t.cdf(-d.mean() / sw, kw - 1):.1%} month {stats.t.cdf(-d.mean() / sm, km - 1):.1%}")
    d = H.d(); hs = H.season[H.ok]
    for x in pd.unique(hs): b = draws(d[hs == x], H.week[H.ok][hs == x]); print(f"    {x} {d[hs == x].mean():+.2f} {ci(b)} on {(hs == x).sum()}")
    k = np.argsort(d); print(f"    2026 without its 3 best matches {np.delete(d, k[:3]).mean():+.2f}, without its 3 worst {np.delete(d, k[-3:]).mean():+.2f}")
    dw = clustered_se(d, H.week[H.ok])[0]; hw = clustered_se(held, S.week[S.ok])[0]; g = d.mean() - held.mean(); se = np.hypot(dw, hw)
    print(f"  2026 minus held-out 2024-25: {g:+.2f}, se {se:.2f}, two-sided p {2 * stats.norm.sf(abs(g / se)):.2f}")
    v = np.array([hw ** 2, dw ** 2]); y = np.array([held.mean(), d.mean()]); m = (y / v).sum() / (1 / v).sum(); print(f"  held-out 2024-25 and 2026 pooled by precision {m:+.2f} +- {1.96 * (1 / v).sum() ** -.5:.2f}; simple average of the two {y.mean():+.2f}")

    print("\n4. NO-SKILL CONTROLS, 2024-25 only (2026 is not scored for these)")
    a0, b0 = P5["xg.7 keep1"], P6["R small five, draw"]; show = lambda n, P: print(f"  {n:78} {S.d(P).mean():+7.2f} {ci(draws(S.d(P), S.week[S.ok]))}")
    show("final model", S.new); show("A state-space alone", a0); show("B learned correction alone", b0)
    Z = [pickle.load(open(path(f"placebo{s}"), "rb")) for s in range(N_PERM)]; flat = pickle.load(open(path("flat"), "rb")); rec = pickle.load(open(path("recal"), "rb"))
    for n, f in (("A, clubs shuffled", lambda a, b: a), ("B, clubs shuffled in every added column, production kept", lambda a, b: b), ("both shuffled, pooled", pool2), ("A shuffled + real B", lambda a, b: pool2(a, b0)), ("real A + B shuffled", lambda a, b: pool2(a0, b))):
        v = np.array([S.d(f(a, b)).mean() for a, b in Z]); print(f"  {n + f' ({N_PERM} shuffles)':78} {v.mean():+7.2f} range {v.min():+.2f} to {v.max():+.2f}")
    show("production re-levelled: learned intercept, slope and draw, no new input", rec); show("A with every club equal, pooled with that", pool2(flat, rec)); show("production pooled with A-every-club-equal (pure shrinkage)", pool2(flat, S.base)); show("real A + re-levelled production", pool2(a0, rec))

    print("\n5. RESULTS, every match with a result")
    for n, s in (("2024-25", S), ("2026", H), ("2024-26", A)):
        x = s.ll(s.new) - s.ll(s.base); b = draws(x, s.week); bm = draws(x, s.month); se = clustered_se(x, s.week)[0]; brier = lambda P: ((P - np.eye(3)[s.r]) ** 2).sum(1); q = brier(s.new) - brier(s.base); qb = draws(q, s.week)
        print(f"  {n:8} n {len(x):4d}  log loss new {s.ll(s.new).mean():.4f} production {s.ll(s.base).mean():.4f}  diff {x.mean():+.4f} week [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] month [{np.percentile(bm, 2.5):+.4f}, {np.percentile(bm, 97.5):+.4f}]  chance < 0 {(b < 0).mean():.0%}  sign-flip p {flip(x, s.week):.2f}  Brier diff {q.mean():+.4f} [{np.percentile(qb, 2.5):+.4f}, {np.percentile(qb, 97.5):+.4f}]")
    x = A.ll(A.new) - A.ll(A.base); se = clustered_se(x, A.week)[0]; unit = se * np.sqrt(len(x)); print(f"  per-match sd of the difference {x.std():.4f}, week-clustered {unit:.4f}")
    for n, e in (("observed, 2024-26", x.mean()), ("implied by the 2026 KL gain", d.mean() / 1000), ("implied by the held-out 2024-25 KL gain", held.mean() / 1000), ("implied by the naive KL gain", S.d().mean() / 1000)):
        N = ((stats.norm.ppf(.975) + stats.norm.ppf(.8)) * unit / e) ** 2; print(f"  matches for 80% power at 5%: {n:40} effect {e:+.5f}  {N:8,.0f} matches, {N / 340:.0f} seasons of 340")
    o = A.ok; c = (A.ll(np.where(np.isfinite(A.C), A.C, 1 / 3)) - A.ll(A.base))[o]; b = draws(c, A.week[o]); print(f"  yardstick: Pinnacle's own close v production on results, {o.sum()} matches: {c.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]; new v production there {x[o].mean():+.4f}")
    edges = {"home": [0, .3, .4, .5, .6, 1], "draw": [0, .2, .23, .26, .29, 1], "away": [0, .15, .25, .35, .45, 1]}
    print("  reliability 2024-26: n, mean price, how often it happened, gap in standard errors")
    for k, side in enumerate(edges):
        for n, P in (("production", A.base), ("new", A.new)):
            p, yv = P[:, k], (A.r == k) * 1.; cells, ece = [], 0
            for lo, hi in zip(edges[side], edges[side][1:]):
                z = (p >= lo) & (p < hi)
                if z.any(): g = yv[z].mean() - p[z].mean(); ece += z.mean() * abs(g); cells.append(f"{lo:.2f}-{hi:.2f}: {z.sum():3d} {p[z].mean():.3f} {yv[z].mean():.3f} ({g / np.sqrt((p[z] * (1 - p[z])).sum()) * z.sum():+.1f})")
            l = np.log(p / (1 - p)); co = np.zeros(2); X = np.c_[np.ones(len(l)), l]
            for _ in range(20): q = 1 / (1 + np.exp(-X @ co)); I = (X * (q * (1 - q))[:, None]).T @ X; co += np.linalg.solve(I, X.T @ (yv - q))
            print(f"    {side:4} {n:10} mean {p.mean():.3f} v {yv.mean():.3f}  avg gap {ece:.3f}  slope {co[1]:.2f}+-{np.linalg.inv(I)[1, 1] ** .5:.2f} | " + " | ".join(cells))


if __name__ == "__main__":
    if sys.argv[1:] == ["cache"]: build(); sys.exit()
    assert not HOLD, "run without LIGAMX_HOLDOUT; the 2026 part is a child process"
    for tag, need in (("2425", ["T_2425", "t5", "t6", "flat", "recal"] + [f"placebo{s}" for s in range(N_PERM)]), ("2026", ["T_2026"])):
        if not all(os.path.exists(path(n)) for n in need): subprocess.run([sys.executable, "-W", "ignore", __file__, "cache"], check=True, env={**os.environ, "LIGAMX_HOLDOUT": "1" if tag == "2026" else "0"})
    class Tee:
        def __init__(s, *f): s.f = f
        def write(s, x): [f.write(x) for f in s.f]
        def flush(s): [f.flush() for f in s.f]
    with open(f"{HERE}/luck.txt", "w") as f: sys.stdout = Tee(sys.__stdout__, f); main(); sys.stdout = sys.__stdout__
