"""The shipped ensemble against the tested research model, match by match."""
import time
from final import *
from betmodel.models.ensemble import Ensemble
t = time.time(); L = Lab(); P = L.run(final(L)); print("research", round(time.time() - t, 1), "s"); t = time.time()
f = pd.read_csv("data/ligamx/matches.csv", low_memory=False)
if not HOLDOUT: f = f[to.played_history(f)._day.reindex(f.index) < "2026-01-01"]
E = Ensemble(f, L.cfg); print("shipped build", round(time.time() - t, 1), "s")
Q = L.run(lambda past, fx, day: E.price(fx, day)); d = np.abs(P - Q).max(1)
print("matches", len(d), "2026" if HOLDOUT else "2024-25", "| both price", int(np.isfinite(d).sum()), "| NaN research/shipped", int(np.isnan(P).any(1).sum()), int(np.isnan(Q).any(1).sum()), "| largest difference", np.nanmax(d), "| KL", round(L.metrics(P)["kl"], 4), round(L.metrics(Q)["kl"], 4))
