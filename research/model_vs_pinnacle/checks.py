"""Could the answer in compare.py be an artefact? Run after it; reads its cache.  harsh = CSL priced 14 days ahead."""
import sys
from compare import *  # noqa: F403

T = pd.concat([pd.read_pickle(f"{CACHE}/mvp_{l}.pkl") for l in ("ligamx", "csl")], ignore_index=True)
T = T[np.isfinite(arr(T, "m")).all(1)].reset_index(drop=True); T["i"] = T.index
Q = np.array([devig(tuple(o)) for o in arr(T, "o")]); M, C, r = arr(T, "m"), arr(T, "c"), T.res.to_numpy()

if sys.argv[1:] == ["harsh"]:
    cfg = load_league("csl"); ens = load_league("ligamx").model.ensemble
    ens = dataclasses.replace(ens, enabled=True, locations={}, correction=dataclasses.replace(ens.correction, max_close_margin=.10))
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, ensemble=ens))
    E = Ensemble(pd.read_csv(paths.for_league("csl").matches_csv, low_memory=False), cfg, auxiliary.load_enabled("csl", cfg))
    g = T[T.league == "csl"].reset_index(drop=True); H = np.full((len(g), 3), np.nan)
    for day, ix in g.groupby("day").indices.items(): H[ix] = E.price(g.iloc[ix][["Home", "Away", "Round"]].reset_index(drop=True), pd.Timestamp(day) - 2 * WEEK)
    ok = np.isfinite(H).all(1); W = weeks(g[ok].reset_index(drop=True)); line("CSL, model 14 days ahead", ll(H[ok], g.res[ok].to_numpy()), ll(Q[g.i[ok]], g.res[ok].to_numpy()), W)
    sys.exit()

print("A. scorer rebuilt by hand, straight from the csv")
for l in ("ligamx", "csl"):
    f = pd.read_csv(f"data/{l}/matches.csv", low_memory=False); f["d"] = pd.to_datetime(f.Date, format="mixed").dt.normalize()
    g = T[T.league == l].merge(f[["d", "Home", "Away", "HG", "AG", "pinnacle_open_h", "pinnacle_open_d", "pinnacle_open_a"]], left_on=["day", "Home", "Away"], right_on=["d", "Home", "Away"], how="left")
    won = np.where(g.HG > g.AG, 0, np.where(g.HG == g.AG, 1, 2)); same = np.isclose(g.o0, g.pinnacle_open_h) & np.isclose(g.o2, g.pinnacle_open_a)
    m = g[["m0", "m1", "m2"]].to_numpy(); inv = 1 / g[["pinnacle_open_h", "pinnacle_open_d", "pinnacle_open_a"]].to_numpy(); inv /= inv.sum(1, keepdims=True); n = np.arange(len(g)); has = np.isfinite(inv).all(1)
    print(f"  {l}: rows {len(g)} (expect {(T.league == l).sum()}), result agrees {(won == g.res).mean():.1%}, opener agrees with the table {same.mean():.1%}, model-opener {(-np.log(m[n, won]) + np.log(inv[n, won]))[has].mean():+.4f} on {has.sum()}")
print("B. odd openers: overround and distance to the close")
mg = (1 / arr(T, "o")).sum(1) - 1; far = np.abs(np.log(C / Q)).max(1)
for l in ("ligamx", "csl"):
    k = (T.league == l).to_numpy(); print(f"  {l}: margin {np.nanmin(mg[k]):.3f} to {np.nanmax(mg[k]):.3f}, median {np.median(mg[k]):.3f}; opener and close differ by over 1.65x on {(far[k] > .5).sum()} matches")
print("C. are a few matches driving it")
for name, k in (("Liga MX", T.league == "ligamx"), ("CSL", T.league == "csl"), ("both", T.league != "")):
    k = k.to_numpy(); d = (ll(M, r) - ll(Q, r))[k]; s = np.sort(d); W = weeks(T[k].reset_index(drop=True))
    calm = (far < .5) | ~np.isfinite(far); g = T[k & calm].reset_index(drop=True)
    print(f"  {name}: mean {d.mean():+.4f}, without the 5 worst for the model {s[:-5].mean():+.4f}, without its 5 best {s[5:].mean():+.4f}, sd a match {d.std():.3f}")
    line("  without matches that moved a lot", ll(M[k & calm], r[k & calm]), ll(Q[k & calm], r[k & calm]), weeks(g))
print("D. does the close drift from the opener toward the model? slope of the move on the gap, home/away log odds")
z = lambda P: np.log(P[:, 0] / P[:, 2])
for name, k in (("Liga MX", T.league == "ligamx"), ("CSL", T.league == "csl"), ("CSL 2024", T.season == "2024"), ("CSL 2025", T.season == "2025"), ("CSL 2026", T.season == "2026"), ("CSL 2026 from July", (T.season == "2026") & (T.day >= "2026-07-01"))):
    k = k.to_numpy() & np.isfinite(C).all(1) & (T.margin <= .10).to_numpy(); x, y = (z(M) - z(Q))[k], (z(C) - z(Q))[k]; W = weeks(T[k].reset_index(drop=True)); ww = W / W.sum(1, keepdims=True)
    sl = lambda w: ((w * x * y).sum(-1) - (w * x).sum(-1) * (w * y).sum(-1)) / ((w * x * x).sum(-1) - (w * x).sum(-1) ** 2); lo, hi = np.percentile(sl(ww), [2.5, 97.5])
    c2 = 2 * np.median(np.abs(y)); m = np.abs(y) <= c2; print(f"  {name:20} n{k.sum():4d}  slope {sl(np.full(k.sum(), 1 / k.sum())):+.2f} [{lo:+.2f}, {hi:+.2f}]   without the biggest moves {np.polyfit(x[m], y[m], 1)[0]:+.2f}")
print("E. controls: a scorer that works must see these")
for name, k in (("Liga MX", T.league == "ligamx"), ("CSL", T.league == "csl")):
    k = k.to_numpy(); g = T[k].reset_index(drop=True); W = weeks(g); rng = np.random.default_rng(1); line(f"{name}: model of another match", ll(M[k][rng.permutation(k.sum())], r[k]), ll(Q[k], r[k]), W)
    h = k & np.isfinite(C).all(1) & (T.margin <= .10).to_numpy(); line(f"{name}: the close as the model", ll(C[h], r[h]), ll(Q[h], r[h]), weeks(T[h].reset_index(drop=True)))
k = ((T.season == "2026") & (T.day >= "2026-07-01")).to_numpy(); line("CSL from July 2026", ll(M[k], r[k]), ll(Q[k], r[k]), weeks(T[k].reset_index(drop=True)))
