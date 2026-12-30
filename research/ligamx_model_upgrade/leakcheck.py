"""Scramble everything from a day on; prices frozen on or before that day must not move."""
from lab import *
L = Lab(); cut = pd.Timestamp("2025-03-01"); early = (L.T.freeze <= cut).to_numpy()
before = L.base[early].copy(); rng = np.random.default_rng(0)
late = L.h._day >= cut; n = late.sum()
for c in ("HG", "AG", "HxG", "AxG"): L.h[c] = L.h[c].astype(float); L.h.loc[late, c] = rng.random(n) * 6
z = rng.dirichlet([1, 1, 1], n); L.h.loc[late, ["close_h", "close_d", "close_a"]] = z
o = 1 / z / 1.02; L.h.loc[late, ["pinnacle_close_h", "pinnacle_close_d", "pinnacle_close_a"]] = o
pr = to.walk_forward(L.h.assign(**{"HExpG+": .5 * L.h.HxG + .5 * L.h.HG, "AExpG+": .5 * L.h.AxG + .5 * L.h.AG}), L.cfg, sorted(L.h._day.unique()), [])
for x in "hda": L.h[f"pure_{x}"] = pr[f"raw_{x}"]
after = L.run(L.production()); print("frozen before the cut:", early.sum(), "largest change", np.abs(after[early] - before).max(), "| after it:", (~early).sum(), "largest change", np.nanmax(np.abs(after[~early] - L.base[~early])))
