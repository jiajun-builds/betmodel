"""Post-hoc, not registered: how much of threshold.py rests on prices that were
hours or days old when the anchor arrived, and on single fixtures."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ligamx_calibration", "scripts"))
from lib import *
c = pd.read_pickle(os.path.join(HERE, "threshold_candidates.pkl"))
stale = -c.lag_h            # >0: Duel was captured this long before the anchor existed
def row(name, d):
    for t in (0.0, 0.025, 0.05, 0.10):
        b = d[d.ev > t]; lo, hi = boot(b.clv) if len(b) > 2 else (np.nan, np.nan)
        print(f"  {name:34s} EV>{t:<5} n={len(b):3d} CLV {b.clv.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
print("age of Duel's price when the anchor landed, h:", stale.describe(percentiles=[.25,.5,.75]).round(1).to_dict())
print("share older than 1h / 6h / 24h:", [(round((stale > h).mean(), 2)) for h in (1, 6, 24)])
row("all", c); row("without Queretaro v Necaxa", c[~((c.home == "Queretaro") & (c.away == "Necaxa") & (c.ev > .4))])
row("Duel <= 6h older than the anchor", c[stale <= 6]); row("Duel > 6h older", c[stale > 6])
ko = c.home.eq("Guadalajara") & c.away.eq("Monterrey")
d = c.sort_values("ev", ascending=False).iloc[1:]; e = d[d.ev.notna()]
rng = np.random.default_rng(1); f = [np.polyfit(*e.iloc[rng.integers(0, len(e), len(e))][["ev", "clv"]].T.values, 1)[0] for _ in range(4000)]
print("T1 slope without the largest EV: %+.3f [%+.3f, %+.3f]" % (np.polyfit(e.ev, e.clv, 1)[0], *np.percentile(f, [2.5, 97.5])))
