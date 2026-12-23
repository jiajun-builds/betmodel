"""The re-test registered 2026-10-14 (research/ligamx_calibration/PLAN.md), run once.

Hold-out: Apertura 2026 regular season from 2026-10-12. C1 xi 0.004 v 0.0015 on the
home share; C2 w 0.137 v 0.38 and C3 w 0.38 v draw-only, three-way."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ligamx_calibration", "scripts"))
from lib import *

FROM, TO = pd.Timestamp("2026-10-12"), pd.Timestamp("2026-11-22")
def held(xi):
    cfg = wf.configure(load_league("ligamx"), xi=xi)
    F = annotate(wf.predict("ligamx", cfg, "2026-10-01"))
    F = F[(F._day >= FROM) & (F._day <= TO) & F.Round.astype(str).str.fullmatch(r"\d+(\.0)?")]
    return F
A, B = held(0.0015), held(0.004)
assert (A.index == B.index).all()
P = ["raw_h", "raw_d", "raw_a"]
print(f"hold-out {len(A)} fixtures {A._day.min().date()}..{A._day.max().date()}, clean close {A.clean.sum()}, "
      f"with opener {(A.clean & A.open_odds.notna()).sum()}")
def show(name, x, l, days):
    order = np.argsort(days, kind="stable"); h = len(x) // 2
    print(f"{name}: n={len(x)} xent {fmt(x)} halves {x[order[:h]].mean():+.5f}/{x[order[h:]].mean():+.5f}  log loss {fmt(l)}")
K = A.clean.to_numpy(); a, b = A[K], B[K]; q = close_share(a); O = list(a.open_odds)
la, lb = share_logit(a), share_logit(b)
cfg = load_league("ligamx").signals.debias
Qa = np.array([debias.apply(tuple(m), cfg, anchor_odds=o)[0] for m, o in zip(a[P].to_numpy(), O)])
Qb = np.array([debias.apply(tuple(m), cfg, anchor_odds=o)[0] for m, o in zip(b[P].to_numpy(), O)])
res = a.Res.values
show("C1 xi 0.004 - 0.0015", bin_xent(lb, q) - bin_xent(la, q), logloss3(b[P].to_numpy(), res) - logloss3(a[P].to_numpy(), res), a._day.to_numpy())
k = a.open_odds.notna().to_numpy(); M = a[P].to_numpy()[k]; o = [x for x in O if x is not None]; C = np.array(list(a.close))[k]
r = res[k]; d = a._day.to_numpy()[k]
w38, w14, w0, dr = hda(M, o, .38), hda(M, o, .137), hda(M, o, 0.0), p0(M, o)
show("C2 w 0.137 - 0.38   ", xent3(w14, C) - xent3(w38, C), logloss3(w14, r) - logloss3(w38, r), d)
show("C3 w 0.38 - draw-only", xent3(w38, C) - xent3(dr, C), logloss3(w38, r) - logloss3(dr, r), d)
show("[description] opener only - w 0.38", xent3(w0, C) - xent3(w38, C), logloss3(w0, r) - logloss3(w38, r), d)
