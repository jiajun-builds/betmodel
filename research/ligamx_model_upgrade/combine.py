"""Combine the track winners on 2024-25, and stress them with missing closes. Never opens 2026.

    python combine.py pools        log-linear pools of the winners
    python combine.py gap 2024H2   score that tournament with the previous one's closes mostly missing
"""
import sys
from lab import *
sys.path.insert(0, HERE + "/tracks")
import t1, t2, t3, t4, t5, t6  # noqa: E402

MODELS = {"t1 club correction": t1.best, "t2 tournament ratings": t2.best, "t3 goals and draw": t3.best,
          "t4 past-close rating": t4.best, "t5 state-space": t5.alone, "t6 learned": t6.best}
PURE = {"t5 pure": t5.pure, "t6 pure": t6.pure}


def pool(Ps, w=None):
    w = np.full(len(Ps), 1 / len(Ps)) if w is None else np.asarray(w)
    z = np.exp(sum(a * np.log(p) for a, p in zip(w, Ps))); return z / z.sum(1, keepdims=True)


def run_all(L, models):
    out = {}
    for n, f in models.items():
        P = L.run(f(L)); out[n] = np.where(np.isfinite(P).all(1)[:, None], P, L.base)
    return out


def half(d): return d.dt.year.astype(str) + np.where(d.dt.month <= 6, "H1", "H2")


if __name__ == "__main__":
    L = Lab()
    if sys.argv[1] == "pools":
        R_ = run_all(L, {**MODELS, **PURE}); a, b, c = (R_[k] for k in ("t4 past-close rating", "t5 state-space", "t6 learned")); d = R_["t2 tournament ratings"]
        S = lambda n, P, cfg: L.score(P, track="combine", name=n, config=cfg)
        for n in R_: m = L.metrics(R_[n]); print(f"{n:24} KL {m['kl']:.2f} diff {m['diff']:+.2f} ll {m['logloss_diff']:+.4f} {({k: round(v, 2) for k, v in m['by_tournament'].items()})}")
        S("t4+t5", pool([a, b]), "equal log pool"); S("t4+t6", pool([a, c]), "equal log pool"); S("t5+t6", pool([b, c]), "equal log pool")
        S("t4+t5+t6", pool([a, b, c]), "equal log pool"); S("t2+t5+t6", pool([d, b, c]), "equal log pool")
        S("all six", pool([R_[k] for k in MODELS]), "equal log pool"); S("pure t5+t6", pool([R_[k] for k in PURE]), "equal log pool, no market data")
        l = [np.log(R_[k][:, 0] / R_[k][:, 2]) for k in MODELS]; print("agreement (corr of home-away logit)\n", np.corrcoef(l).round(3))
    if sys.argv[1] == "gap":
        t = sys.argv[2]; prev = {"2024H2": "2024H1", "2025H1": "2024H2", "2025H2": "2025H1"}[t]
        k = (half(L.T._day) == t).to_numpy(); L.T = L.T[k]; L.base = L.base[k]; full = run_all(L, MODELS); prod_full = L.base.copy()
        g = L.h[(half(L.h._day) == prev) & L.h.close_h.notna()].index[:-32]      # as 2026: only the last 32 closes of the previous half survive
        L.h.loc[g, [c for c in L.h if c.startswith("close_") or c.startswith("pinnacle_close_")]] = np.nan
        L.base = L.run(L.production()); gap = run_all(L, MODELS); K = lambda P: L.metrics(P, prod_full)["kl"]
        print(f"{t}: {len(g)} closes of {prev} removed"); print(f"  {'production':24} full {K(prod_full):5.2f} gap {K(L.base):5.2f}")
        for n in MODELS: print(f"  {n:24} full {K(full[n]):5.2f} gap {K(gap[n]):5.2f}")
        for n, q in (("t4+t5+t6", ("t4 past-close rating", "t5 state-space", "t6 learned")), ("t5+t6", ("t5 state-space", "t6 learned")), ("t2+t5+t6", ("t2 tournament ratings", "t5 state-space", "t6 learned")), ("all six", tuple(MODELS))):
            print(f"  {n:24} full {K(pool([full[x] for x in q])):5.2f} gap {K(pool([gap[x] for x in q])):5.2f}")
