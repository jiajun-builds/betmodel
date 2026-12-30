"""The chosen model, and the one run on 2026.

    python final.py leak | jitter            checks on 2024-25
    LIGAMX_HOLDOUT=1 python final.py open    the single locked run
"""
import sys
from combine import *


def final(L):
    """Equal log-linear pool of the state-space ratings (t5.BEST) and the learned correction (t6.BEST)."""
    a, b = t5.alone(L), t6.best(L); prod = L.production()
    def predict(past, fx, day):
        p, q, r = (np.asarray(f(past.copy(), fx.copy(), day), float) for f in (a, b, prod))
        q = np.where(np.isfinite(q).all(1)[:, None], q, r); p = np.where(np.isfinite(p).all(1)[:, None], p, r)
        return pool([p, q])
    return predict


if __name__ == "__main__":
    L = Lab()
    if sys.argv[1] == "leak":
        P = L.run(final(L)); m = L.metrics(P); print("final on 2024-25: KL", round(m["kl"], 2), "diff", round(m["diff"], 2))
        cut = pd.Timestamp("2025-03-01"); early = (L.T.freeze <= cut).to_numpy(); late = L.h._day >= cut; n = late.sum(); r = np.random.default_rng(0)
        for c in ("HG", "AG", "HxG", "AxG"): L.h[c] = L.h[c].astype(float); L.h.loc[late, c] = r.random(n) * 6
        z = r.dirichlet([3, 3, 3], n); L.h.loc[late, ["close_h", "close_d", "close_a"]] = z; L.h.loc[late, ["pinnacle_close_h", "pinnacle_close_d", "pinnacle_close_a"]] = 1 / z / 1.02
        L.h.loc[late, "HExpG+"] = (L.h.HxG + L.h.HG)[late] / 2; L.h.loc[late, "AExpG+"] = (L.h.AxG + L.h.AG)[late] / 2
        L.h.loc[late, ["pure_h", "pure_d", "pure_a"]] = r.dirichlet([3, 3, 3], n); L.h.loc[late, "Res"] = r.choice(list("HDA"), n)
        e = np.abs(L.run(final(L)) - P); print("scrambled from", cut.date(), "| largest move before", np.nanmax(e[early]), "after", np.nanmax(e[~early]))
    if sys.argv[1] == "jitter":
        k = L.run(t5.alone(L)); xy, alt = dict(t6.XY), dict(t6.ALT)
        for s in range(4):
            r = np.random.default_rng(s); g = 0. if s == 0 else 1.
            t6.XY.update({c: tuple(np.array(v) + g * r.normal(0, .3, 2)) for c, v in xy.items()}); t6.ALT.update({c: v + g * r.normal(0, 100) for c, v in alt.items()})
            q = L.run(t6.best(L)); q = np.where(np.isfinite(q).all(1)[:, None], q, L.base); print("coordinates", "as typed" if s == 0 else f"moved ~33 km, altitude ~100 m, draw {s}", round(L.metrics(pool([k, q]))["kl"], 2), flush=True)
    if sys.argv[1] == "open":
        assert HOLDOUT
        for n, f in (("FINAL t5+t6", final(L)), ("PURE t5 (description)", t5.pure(L))):
            P, m = L.score(f, track="holdout", name=n, config="see BRIEF.md, frozen before opening"); print(json.dumps(m, default=str))
            np.save(os.path.join(os.environ["OUT"], n.split()[0] + ".npy"), P)
        L.T.assign(base_h=L.base[:, 0], base_d=L.base[:, 1], base_a=L.base[:, 2]).to_pickle(os.path.join(os.environ["OUT"], "T.pkl"))
