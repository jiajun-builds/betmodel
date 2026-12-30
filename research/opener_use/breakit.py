#!/usr/bin/env python3
"""Attempts to break study.py's readings. PYTHONPATH=src OUT=<scratch dir> python research/opener_use/breakit.py"""
from betmodel.dates import local_matchday
from study import *  # noqa: F401,F403


def diff(name, a, b, col="clv"):
    """Mean of a minus mean of b, whole weeks resampled together."""
    a, b = a[a[col].notna()], b[b[col].notna()]; W = weeks(np.r_[a.day.to_numpy(), b.day.to_numpy()]); A, B = W[:, :len(a)], W[:, len(a):]; ok = (A.sum(1) > 0) & (B.sum(1) > 0)
    d = (A @ a[col].to_numpy())[ok] / A.sum(1)[ok] - (B @ b[col].to_numpy())[ok] / B.sum(1)[ok]; print(f"  {name:62} {a[col].mean():+.1%} on {len(a)} v {b[col].mean():+.1%} on {len(b)}, difference {a[col].mean()-b[col].mean():+.1%} [{np.percentile(d, 2.5):+.1%}, {np.percentile(d, 97.5):+.1%}]")


print("TEST 1. proportional no-vig on the opener"); test1(table1("prop"), brief=True)
print("\nobserved openers only (Liga MX)"); test1(table1(observed=True), brief=True)
T = table1(); ok, p, w = predict1(T); C, X = arr(T, "c"), hda(T, "xc"); L = ok & (T.league == "ligamx").to_numpy()
for c in "cd":
    d = kl(C[L], p[c][L]) - kl(C[L], p["a"][L]); keep = np.argsort(-abs(d))[1:]; W = weeks(T.day[L]); print(f"\nLiga MX, {NAMES[c]}, without the match that matters most"); say("Pinnacle close", d[keep], W[:, keep])
E = rd("pr_ligamx_duel"); E = E[np.isfinite(hda(E, "early_v")).all(1) & E.pinnacle_h.notna() & E.pc_h.notna()]; q = novig(E[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float)); W = weeks(E.day)
print("\nLiga MX, model frozen 14 days ahead"); say("model alone - opener", kl(hda(E, "pc"), hda(E, "early_v")) - kl(hda(E, "pc"), q), W); say("0.38 mix - opener", kl(hda(E, "pc"), pool(hda(E, "early_v"), q, .38)) - kl(hda(E, "pc"), q), W)
k = ok & (T.league == "csl").to_numpy() & np.isfinite(X).all(1); print("\nCSL's 2026 matches with an exchange close, judged on both closes: is it the yardstick or the months?")
say("0.38 mix - opener, Pinnacle close", kl(C[k], p["c"][k]) - kl(C[k], p["a"][k]), weeks(T.day[k])); say("0.38 mix - opener, exchange close", kl(X[k], p["c"][k]) - kl(X[k], p["a"][k]), weeks(T.day[k]))
g = (ratios(p["b"][k]) - ratios(p["a"][k]))[:, 0]; y = (ratios(C[k]) - ratios(p["a"][k]))[:, 0]; Z = T[k].assign(pull=-g * y); clubs = pd.concat([Z.groupby("Home").pull.sum(), Z.groupby("Away").pull.sum()], axis=1).fillna(0).sum(1).sort_values()[::-1]; print("     clubs that hurt the model most:", clubs.head(3).round(2).to_dict(), "| all", round(Z.pull.sum(), 2))
top = clubs.index[0]; j = ~((T.Home == top) | (T.Away == top)).to_numpy() & k; say(f"     0.38 mix - opener without {top}", kl(C[j], p["c"][j]) - kl(C[j], p["a"][j]), weeks(T.day[j]))

print("\nTEST 3, Liga MX")
T = rd("pr_ligamx_duel"); T = T[T.duel_at.notna()].sort_values("day").reset_index(drop=True); M = hda(T, "soft_v"); Q = novig(T[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float)); has = np.isfinite(Q).all(1); rich = (T.evidence >= 15).to_numpy()
lag = (T.pinnacle_held - T.duel_at).dt.total_seconds() / 60; fresh, stale = has & (lag <= 5).to_numpy(), has & (lag > 5).to_numpy(); sure = T.duel_order.eq("soft first").to_numpy(); proven = T.pinnacle_proof.eq("observed").to_numpy()
for bar in (.03, .05, .10):
    B = bets(T, M, bar, "duel", rich & has); print(f" bar {bar:.0%}")
    diff("opener agrees v rejects", B[B.q > 0], B[B.q <= 0]); diff("     on the exchange close", B[B.q > 0], B[B.q <= 0], "xclv"); diff("Duel first v Pinnacle already up or same tick", B[stale[B.i]], B[fresh[B.i]])
B = bets(T, M, .05, "duel", rich & has); print(" bar 5%, harsher samples")
diff("agrees v rejects, opener proven observed", B[(B.q > 0) & proven[B.i]], B[(B.q <= 0) & proven[B.i]]); diff("agrees v rejects, Duel certainly first", B[(B.q > 0) & sure[B.i]], B[(B.q <= 0) & sure[B.i]]); b = B[B.clv.notna()]; b = b.drop(b.clv.idxmax()); diff("agrees v rejects, without the best bet", b[b.q > 0], b[b.q <= 0])
R = novig(T[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float), "prop"); o = T[["duel_h", "duel_d", "duel_a"]].to_numpy(float); B["q2"] = o[B.i, B.side] * R[B.i, B.side] - 1; diff("agrees v rejects, proportional no-vig", B[B.q2 > 0], B[B.q2 <= 0])
c = pd.concat([T.home, T.away]).unique(); worst = []
for x in c: z = B[~T.home[B.i].eq(x).to_numpy() & ~T.away[B.i].eq(x).to_numpy() & B.clv.notna()]; worst.append((z[z.q > 0].clv.mean() - z[z.q <= 0].clv.mean(), x))
print(f"     leaving out any one club, the smallest agrees-minus-rejects gap is {min(worst)[0]:+.1%} (without {min(worst)[1]})")
B = bets(T, M, .10, "duel", rich); print("\n every early bet above 10%, in order:"); B["order"] = T.duel_order[B.i].to_numpy(); B["lag_h"] = (lag[B.i] / 60).round(1).to_numpy(); print(B[["day", "match", "side", "odds", "gap", "q", "clv", "xclv", "order", "lag_h"]].round(3).to_string(index=False))

print("\nADDED AFTER SCORING")
H = pd.read_csv("research/anchor_value/duel_first_check.csv", dtype=str, on_bad_lines="error"); H = H[H.grade == "D"]      # D: the owner found Pinnacle had been first
wrong = {(r.home, r.away) for r in H.itertuples()} | {("Guadalajara", "Monterrey")}      # that row's columns are shifted in the file
flip = np.array([(r.home, r.away) in wrong and str(r.day.date()) >= "2026-12-01" for r in T.itertuples()]); print("matches the owner's hand check moves to Pinnacle first:", [f"{r.home} v {r.away} {r.day.date()}" for r in T[flip].itertuples()])
fresh2, stale2 = fresh | (flip & has), stale & ~flip
for bar in (.05, .10):
    B = bets(T, M, bar, "duel", rich & has); print(f" bar {bar:.0%}, orders corrected by hand"); diff("Duel first v Pinnacle already up or same tick", B[stale2[B.i]], B[fresh2[B.i]])
    A = bets(T, M, bar, "duel", rich); veto = fresh2[A.i] & (A.q <= 0).to_numpy(); show("live rule", A); show("live rule, skipping bets an opener already up rejects", A[~veto]); show("     the bets skipped", A[veto])
for b, n in (("onexbet", "CSL, 1xBet"), ("duel", "CSL, Duel")):
    Y = rd(f"pr_csl_{b}"); Y = Y[Y[f"{b}_at"].notna()].sort_values("day").reset_index(drop=True); m = hda(Y, "soft_v"); r = (Y.evidence >= 15).to_numpy()
    for tag, keep in (("", np.ones(len(Y), bool)), (" without Qingdao Hainiu", ~(Y.home.eq("Qingdao Hainiu") | Y.away.eq("Qingdao Hainiu")).to_numpy())):
        B = bets(Y, m, .03, b, r & keep & Y.pinnacle_h.notna().to_numpy()); diff(f"{n}, 3% bar{tag}: agrees v rejects", B[B.q > 0], B[B.q <= 0])
B = bets(T, M, .05, "duel", rich & has); a, z = B[(B.q > 0)].clv.dropna(), B[(B.q <= 0)].clv.dropna()
for eff in (.26, .13): print(f"     graded bets needed in each group to show a {eff:.0%} gap 8 times in 10: {int(np.ceil(7.84 * (a.var() + z.var()) / eff ** 2))}  (Apertura gave {len(a)} and {len(z)})")
