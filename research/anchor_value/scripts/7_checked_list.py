# Act at once against waiting, on the matches whose "Duel first" was checked (duel_first_check.csv).
import io,contextlib,runpy; buf=io.StringIO()
with contextlib.redirect_stdout(buf): G=runpy.run_path("research/anchor_value/scripts/6_early_rules.py")
np,pd,D,bets,show,W_,cfg=[G[k] for k in("np","pd","D","bets","show","W_","cfg")]; from betmodel.signals import debias
X=pd.read_csv("research/anchor_value/duel_first_check.csv",dtype=str); P=D[D.lead>.5].copy()
P["k"]=[(f.rsplit(" ",1)[0],round(l,1)) for f,l in zip(P.fx,P.lead)]; g={(f"{r.home} v {r.away}",float(r.hours_duel_ahead)):r.grade for r in X.itertuples()}; P["grade"]=P.k.map(g); assert len(P)==len(X)==60 and P.grade.notna().all()
w=cfg.signals.debias.pool_weight; P["pooled"]=[np.array(debias.pool(tuple(l),a,w)) for l,a in zip(P.land,P.a)]
for nm,Y in(("all 60",P),("A: Duel first, solid or checked",P[P.grade=="A"]),("all but the wrong ones (A+C)",P[P.grade!="D"])):
    print(f"{nm}: {len(Y)}\n  at once {show(bets(Y,'post',.05),len(Y))}\n  wait    {show(bets(Y,'pooled',.05),len(Y))}\n  hours to Pinnacle's price: median {Y.lead.median():.0f}, worst {Y.lead.max():.0f}")
print("bets on the wrong ones:"); [print(" ",c,bets(P[P.grade=="D"],c,.05).round(3).to_dict("records")) for c in("post","pooled")]
