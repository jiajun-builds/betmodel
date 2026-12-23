import sys,os,runpy,io,contextlib; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
from betmodel.dates import local_matchday
from betmodel.odds.reduce import collapse_opens
S=os.environ["S"]; L="ligamx"; cfg=load_league(L); opens=collapse_opens(L,cfg); w=cfg.signals.debias.pool_weight; rng=np.random.default_rng(5)
sys.argv=["x",L,".06"]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): G=runpy.run_path("research/anchor_value/scripts/2_market_rating.py")
mk,best,w_m,lp=G["mk"],G["best"],G["w_m"],G["lp"]; sl=lambda p:lg(p[0]/(p[0]+p[2])); kl=lambda p,q:(q*np.log(q/p)).sum()*1000
F=G["F"]; F=F[F.close.notna()&F.mkt.notna()]; A=pd.read_pickle(f"{S}/asof.pkl").set_index("fx"); W=pd.read_csv(f"data/{L}/capture_watch.csv",dtype=str); R=[]
for _,r in F[F._day>="2026-07-15"].iterrows():
    ko=pd.to_datetime(r.kickoff_utc,utc=True,errors="coerce")
    if pd.isna(ko): continue
    day=local_matchday(ko.to_pydatetime(),cfg.timezone); fx=f"{r.Home} v {r.Away} {day}"
    if fx not in A.index: continue
    a=A.loc[fx]; p,q=[opens.get((r.Home,r.Away,day,b)) for b in("pinnacle","duel")]; d=min(q["captured_at"].tz_convert(cfg.timezone).tz_localize(None).normalize(),r._day)
    s=W[(W.home_team==r.Home)&(W.away_team==r.Away)&(W.bookmaker=="pinnacle")]; s=s[s.matchday.isna()|(s.matchday==str(day))]; last=pd.to_datetime(s.last_seen_unpriced_at,utc=True,errors="coerce").max()
    R.append(dict(fx=fx,Home=r.Home,Away=r.Away,_day=d,md=r._day,o=a.o,a=a.a,lead=a.lead,ev=r.evidence,post=np.array(a.post),land=None if a.land is None else np.array(a.land),close=r.close,res=a.res,hko=(ko-q["captured_at"]).total_seconds()/3600,proof=p["proof"] if p else "",seen_after=(last-q["captured_at"]).total_seconds()/3600 if pd.notna(last) else np.nan))
D=pd.DataFrame(R); D["mkt"]=mk(D,best[1],best[2]); D["early"]=[None if m is None else lp((r,m),(w_m,1-w_m)) for r,m in zip(D.post,D.mkt)]; D["duel"]=[np.array(devig(o)) for o in D.o]; D["pin"]=[None if a is None else np.array(devig(a)) for a in D.a]; D.to_pickle(f"{S}/E.pkl")
P=D[D.lead.notna()]; print("== 1. who posts first:",len(D),"Duel openers;",len(P),"with Pinnacle's; Duel first",(P.lead>.5).sum(),"| our records show Pinnacle still UNPRICED after Duel posted on",((P.lead>.5)&(P.seen_after>0)).sum(),"of them, by >6h on",((P.lead>.5)&(P.seen_after>6)).sum(),"| no Pinnacle opener:",D.lead.isna().sum(),"of which seen unpriced after Duel:",(D.lead.isna()&(D.seen_after>0)).sum())
D["pre"]=(D.lead>.5)|(D.lead.isna()&(D.seen_after>0)); D["grp"]=np.where(D.lead>.5,"Duel first",np.where(D.lead<=.5,"Pinnacle first","no Pinnacle"))
print("== 2. how wrong is Duel's opener, distance to Pinnacle's close (KL x1000)")
for g,Y in D.groupby("grp"):
    k=lambda c:np.array([np.nan if x is None else kl(x,z) for x,z in zip(Y[c],Y.close)]); du=k("duel"); s=f"  {g:15} n{len(Y):3d} Duel {np.nanmean(du):5.1f} | Pinnacle opener {np.nanmean(k('pin')):5.1f}"
    for c in("post","mkt","early"):
        e=k(c)-du; e=e[~np.isnan(e)]; lo,hi=boot(e); s+=f" | {c} {np.nanmean(k(c)):.1f} (vs Duel {e.mean():+.1f} [{lo:+.1f},{hi:+.1f}])"
    print(s)
# dev set: Betano, weight on the forecast against the book's own opener, chosen on closes
B=F[np.array([triple(r,"betano","open") is not None for _,r in F.iterrows()])&(F._day<"2026-07-01")].copy(); B["o"]=[triple(r,"betano","open") for _,r in B.iterrows()]; B["duel"]=[np.array(devig(o)) for o in B.o]; B["post"]=[np.array(x) for x in B.raw]; B["res"]=["HDA".index(x) for x in B.Res]; B["ev"]=B.evidence; B["fx"]=B.Home+B.Away+B.Date
ws=np.linspace(0,1,41); W_={}
for c in("post","mkt","early"):
    f=lambda Z:[np.mean([kl(lp((m,d),(x,1-x)),q) for m,d,q in zip(Z[c],Z.duel,Z.close)]) for x in ws]; W_[c]=ws[np.argmin(f(B))]; Y=D[D.pre]; v=f(Y); print(f"  weight on {c} beside the book's own opener: Betano (dev) {W_[c]:.2f}; Duel-first best {ws[np.argmin(v)]:.2f}; at dev weight Duel-first distance {np.interp(W_[c],ws,v):.1f} vs Duel alone {v[0]:.1f}")
def bets(Z,c,t,x=None):
    out=[]
    for _,r in Z.iterrows():
        if r.ev<cfg.signals.min_team_evidence or r[c] is None: continue
        m=r[c] if x is None else lp((r[c],r.duel),(x,1-x)); e,i=max((m[i]*r.o[i]-1,i) for i in(0,2))
        if e>t: out.append((r.close[i]*r.o[i]-1,r.o[i]*(r.res==i)-1,r.fx,(r.pin[i]*r.o[i]-1) if "pin" in r and r.pin is not None else np.nan))
    return pd.DataFrame(out,columns=["clv","pl","fx","vpin"])
def show(b,n):
    if len(b)<4: return f"n{len(b)}"
    x=np.sort(b.clv.to_numpy()); lo,hi=boot(x); return f"n{len(b):3d}/{n} CLV {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] med {np.median(x):+.3f} ex-best {x[:-1].mean():+.3f} PL {b.pl.sum():+5.1f}"
print("== 3. rules needing no Pinnacle opener (evidence gate on)")
for c in("post","mkt","early"):
    for t,x in((.05,None),(.10,None),(.0,"dev"),(.05,"dev")):
        xx=W_[c] if x else None; print(f"  {c:5}{' shrunk' if x else '':7}>{t:.2f} | Betano dev {show(bets(B,c,t,xx),len(B))}\n{'':21}| DUEL before Pinnacle {show(bets(D[D.pre],c,t,xx),D.pre.sum())}\n{'':21}| Duel, all fixtures {show(bets(D,c,t,xx),len(D))}")
print("== 4. where the move happens on Duel-first, home share logit")
Y=D[(D.lead>.5)]; d=np.array([sl(x) for x in Y.duel]); p=np.array([sl(x) for x in Y.pin]); c=np.array([sl(x) for x in Y.close]); m=np.array([sl(x) for x in Y.post])
print(f"  Duel->Pinnacle opener sd {np.std(p-d):.3f}; Pinnacle opener->close sd {np.std(c-p):.3f}; corr(model-Duel, Duel->Pin open) {np.corrcoef(m-d,p-d)[0,1]:+.2f}; corr(model-Duel, Pin open->close) {np.corrcoef(m-d,c-p)[0,1]:+.2f}; corr(Pin open-Duel, Duel->close) {np.corrcoef(p-d,c-d)[0,1]:+.2f}")
Y=D[(D.lead>.5)&(D.seen_after>0)]; print("  only where we saw Pinnacle unpriced after Duel posted:",len(Y),"fixtures | model>.05",show(bets(Y,"post",.05),len(Y)),"| shrunk>.05",show(bets(Y,"post",.05,W_["post"]),len(Y)))
P=D[D.pre]; ci=lambda x:"[%+.3f,%+.3f]"%tuple(boot(np.array(x)))
print("== A. judged against Pinnacle's opener (known ~65h after Duel) and close")
for nm,c,t,x in(("model >.05","post",.05,None),("model shrunk >.05","post",.05,W_["post"]),("early shrunk >.05","early",.05,W_["early"]),("market rating shrunk >.05","mkt",.05,W_["mkt"])):
    b=bets(P,c,t,x); print(f"  {nm:26} n{len(b)} vs Pinnacle opener {b.vpin.mean():+.3f} {ci(b.vpin)} sd {b.vpin.std():.2f} med {b.vpin.median():+.3f} ex-best {np.sort(b.vpin)[:-1].mean():+.3f} positive {(b.vpin>0).mean():.0%} | vs close {b.clv.mean():+.3f} sd {b.clv.std():.2f} ex-best sd {np.sort(b.clv)[:-1].std():.2f}")
b=bets(P,"post",.05,W_["post"]).round(3); print(b.to_string(index=False)); y=np.sort(b.clv)[:-1]; print("  shrunk model ex-best interval",ci(y))
print("== B. by how far ahead Duel posted")
for nm,Y in((">7 days out",P[P.hko>168]),("<=7 days out",P[P.hko<=168]),("lead>24h",P[P.lead>24]),("lead<=24h",P[P.lead<=24])):
    dx=np.array([sl(m)-sl(d) for m,d in zip(Y.post,Y.duel)]); dy=np.array([sl(m)-sl(d) for m,d in zip(Y.close,Y.duel)]); bb=bets(Y,"post",.05); bs=[(lambda i:(dx[i]@dy[i])/(dx[i]@dx[i]))(rng.integers(0,len(dx),len(dx))) for _ in range(2000)]
    print(f"  {nm:13} n{len(Y)} Duel dist {np.mean([kl(d,c) for d,c in zip(Y.duel,Y.close)]):.1f} | toward model {(dx@dy)/(dx@dx):+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] | model>.05 n{len(bb)} CLV {bb.clv.mean():+.3f} med {bb.clv.median():+.3f}")
Z=P[~P.fx.str.contains("Queretaro v Necaxa")]; dx=np.array([sl(m)-sl(d) for m,d in zip(Z.post,Z.duel)]); dy=np.array([sl(m)-sl(d) for m,d in zip(Z.close,Z.duel)]); bs=[(lambda i:(dx[i]@dy[i])/(dx[i]@dx[i]))(rng.integers(0,len(dx),len(dx))) for _ in range(4000)]; print(f"  without Queretaro v Necaxa: toward model {(dx@dy)/(dx@dx):+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
print("== C. bets needed for 80% power (one-sided 2.5%), CLV sd .20 / .28"); 
for m in(.03,.05,.07,.10,.15): print(f"  true CLV {m:+.0%}: {int(np.ceil((2.8*.20/m)**2))} / {int(np.ceil((2.8*.28/m)**2))}")
print("  rate: bets per matchweek this Apertura (model>.05):",round(len(bets(P,"post",.05))/17,2),"all Duel fixtures",len(D))
r=P[P.fx.str.contains("Queretaro v Necaxa")].iloc[0]; print("Queretaro v Necaxa: Duel",r.o,"Pinnacle opener",r.a,"close fair odds",(1/r.close).round(2),"model fair",(1/r.post).round(2),"hours out",round(r.hko))
print("Betano opener distance to close",np.mean([kl(d,c) for d,c in zip(B.duel,B.close)]).round(1),"vs model",np.mean([kl(d,c) for d,c in zip(B.post,B.close)]).round(1))
print("== D. bet at once, or wait for Pinnacle"); from betmodel.signals import debias
P=D[D.pre&D.a.notna()]; w=cfg.signals.debias.pool_weight; n=len(P); rows=[]
for _,r in P.iterrows():
    if r.ev<cfg.signals.min_team_evidence: rows.append((np.nan,)*4); continue
    mg=sum(1/o for o in r.o); e,i=max((r.post[k]*r.o[k]-1,k) for k in(0,2)); pl=debias.pool(tuple(r.land),r.a,w); f,j=max((pl[k]*r.o[k]-1,k) for k in(0,2)); new=[1/(q*mg) for q in r.pin]; g,h=max((pl[k]*new[k]-1,k) for k in(0,2))
    rows.append((r.close[i]*r.o[i]-1 if e>.05 else np.nan, r.close[j]*r.o[j]-1 if f>.05 else np.nan, r.close[j]*new[j]-1 if f>.05 else np.nan, r.close[h]*new[h]-1 if g>.05 else np.nan))
R=np.array(rows,float); tot=lambda c:np.nansum(R[:,c])
for c,nm in enumerate(("bet at once, no Pinnacle","wait, Duel's price unchanged","same bets, Duel moved to Pinnacle","wait and re-judge, Duel moved")):
    x=R[:,c][~np.isnan(R[:,c])]; print(f"  {nm:36} n{len(x):3d} CLV {x.mean():+.3f} [%+.3f,%+.3f] total {x.sum():+.2f}"%(tuple(boot(x)) if len(x)>3 else(np.nan,np.nan)))
rng=np.random.default_rng(0); I=rng.integers(0,n,(4000,n))
for c,nm in((1,"waiting at the unchanged price"),(3,"waiting and re-judging at a moved price")):
    d=np.nansum(R[:,0][I],1)-np.nansum(R[:,c][I],1); print(f"  early minus {nm}: total CLV {tot(0)-tot(c):+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]")
print("  early wins on total CLV if the old price survives less often than",round((tot(0)-tot(3))/(tot(1)-tot(3)),2)); L=P.lead; print("  hours from Duel's price to a decision: now median %.0f, mean %.0f, worst %.0f; early 0"%(L.median(),L.mean(),L.max()))
