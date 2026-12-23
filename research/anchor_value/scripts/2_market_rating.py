import sys,os; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
S=os.environ["S"]; L=sys.argv[1]; CM=float(sys.argv[2]) if len(sys.argv)>2 else .06
def fair(r,pre,ph,mx=.12):
    o=triple(r,pre,ph); return None if o is None or not 0<=sum(1/v for v in o)-1<=mx else np.array(devig(o))
# --- market rating from past closes only: home share + draw, ridge, time decay
allm=pd.read_csv(f"data/{L}/matches.csv",low_memory=False); allm=allm[allm.Res.isin(list("HDA"))].copy()
from betmodel.dates import parse_date_only_series
allm["_day"]=parse_date_only_series(allm["Date"]); allm["q"]=[fair(r,"pinnacle","close",CM) for _,r in allm.iterrows()]
Q=allm[allm.q.notna()].sort_values("_day"); T=sorted(set(Q.Home)|set(Q.Away)); ix={t:i for i,t in enumerate(T)}; n=len(T)
y1=np.array([lg(q[0]/(q[0]+q[2])) for q in Q.q]); y2=np.array([lg(q[1]) for q in Q.q]); D=Q._day.to_numpy()
A=np.zeros((len(Q),n+1)); B=np.zeros((len(Q),n+2)); 
for k,(h,a) in enumerate(zip(Q.Home,Q.Away)): A[k,[ix[h],ix[a],n]]=1,-1,1; B[k,[ix[h],ix[a],n]]=1,1,1
B[:,n+1]=y1**2
def mk(F,xi,lam):
    out=[]; cache={}
    for d,h,a in zip(F._day,F.Home,F.Away):
        if h not in ix or a not in ix: out.append(None); continue
        if d not in cache:
            m=D<np.datetime64(d); w=np.exp(-xi*(np.datetime64(d)-D[m]).astype("timedelta64[D]").astype(float))
            sol=[]
            for X,y,l2,free in((A,y1,lam,1),(B,y2,lam*4,2)):
                Xm=X[m]; P=np.eye(X.shape[1])*l2; P[-free:,-free:]=np.eye(free)*1e-6; sol.append(np.linalg.solve(Xm.T@(Xm*w[:,None])+P,Xm.T@(w*y[m])))
            cache[d]=(sol,w@A[m][:, :n].__abs__())
        (s1,s2),ev=cache[d]; i,j=ix[h],ix[a]
        if min(ev[i],ev[j])<0.3: out.append(None); continue
        z=s1[i]-s1[j]+s1[n]; pd_=sg(s2[i]+s2[j]+s2[n]+s2[n+1]*z*z); out.append(np.array([(1-pd_)*sg(z),pd_,(1-pd_)*(1-sg(z))]))
    return out
F=pd.read_pickle(f"{S}/P_{L}.pkl").copy(); F["close"]=[fair(r,"pinnacle","close",CM) for _,r in F.iterrows()]; F["open"]=[fair(r,"pinnacle","open",.09) for _,r in F.iterrows()]
F["raw"]=[np.array(x) for x in F[["raw_h","raw_d","raw_a"]].to_numpy(float)]
C=F[F.close.notna()]; kl=lambda P,Q_:np.array([(q*np.log(q/p)).sum() for p,q in zip(P,Q_)])
tune=C[C._day<"2025-01-01"]; best=None
for xi in(.002,.004,.008,.012,.02):
    for lam in(.1,.3,1,3):
        p=mk(tune,xi,lam); ok=[x is not None for x in p]; v=kl([x for x in p if x is not None],tune.close[ok]).mean()
        if best is None or v<best[0]: best=(v,xi,lam)
print(L,"market rating tuned on 2024 only:",best); F["mkt"]=mk(F,best[1],best[2])
def lp(ps,ws):
    z=sum(w*np.log(p) for p,w in zip(ps,ws)); z=np.exp(z-z.max()); return z/z.sum()
tune=F[(F._day<"2025-01-01")&F.close.notna()&F.mkt.notna()]
ws=np.linspace(0,1,21); w_m=ws[np.argmin([kl([lp((r,m),(w,1-w)) for r,m in zip(tune.raw,tune.mkt)],tune.close).mean() for w in ws])]
print(" xG weight beside market rating (tuned 2024):",w_m); F["early"]=[None if m is None else lp((r,m),(w_m,1-w_m)) for r,m in zip(F.raw,F.mkt)]
F["pool"]=[None if o is None else lp((r,o),(.38,.62)) for r,o in zip(F.raw,F.open)]
F["pool_e"]=[None if o is None or e is None else lp((e,o),(.38,.62)) for e,o in zip(F.early,F.open)]
F.to_pickle(f"{S}/M_{L}.pkl")
T=F[(F._day>="2025-01-01")&F.close.notna()&F.mkt.notna()]; TO=T[T.open.notna()]
def row(X,cols,ref):
    base=kl(X[ref],X.close)
    for c in cols:
        k=kl(X[c],X.close); ll=np.array([-np.log(p["HDA".index(r)]) for p,r in zip(X[c],X.Res)]); llr=np.array([-np.log(p["HDA".index(r)]) for p,r in zip(X[ref],X.Res)])
        lo,hi=boot(k-base) if c!=ref else(0,0); a,b=boot(ll-llr) if c!=ref else(0,0)
        print(f"   {c:7} distance to close {k.mean()*1000:6.2f}  vs {ref} {(k-base).mean()*1000:+6.2f} [{lo*1000:+.2f},{hi*1000:+.2f}]   result logloss {ll.mean():.4f} ({(ll-llr).mean():+.4f} [{a:+.4f},{b:+.4f}])")
print(f" OUT OF SAMPLE 2025+, all with close n={len(T)}"); row(T,["raw","mkt","early"],"raw")
print(f" same, with Pinnacle opener n={len(TO)}"); row(TO,["raw","mkt","early","open","pool","pool_e"],"open")
# does the model predict where Pinnacle's line goes?
sl=lambda c,X:np.array([lg(p[0]/(p[0]+p[2])) for p in X[c]])
for nm,X in(("2024",F[(F._day<"2025-01-01")&F.close.notna()&F.open.notna()&F.mkt.notna()]),("2025+",TO)):
    if len(X)<30: continue
    dy=sl("close",X)-sl("open",X)
    for c in("raw","mkt","early"):
        dx=sl(c,X)-sl("open",X); rng=np.random.default_rng(0); b=(dx@dy)/(dx@dx); bs=[(lambda i:(dx[i]@dy[i])/(dx[i]@dx[i]))(rng.integers(0,len(dx),len(dx))) for _ in range(2000)]
        print(f"   {nm}: close moves {b:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] of the gap from opener toward {c} (n={len(X)}, corr {np.corrcoef(dx,dy)[0,1]:+.2f})")
print(" by season, distance to close x1000 (raw / early / open / pool), n:")
for s,X in TO.groupby("Season"): print("  ",s,len(X),*[f"{c} {kl(X[c],X.close).mean()*1000:.1f}" for c in("raw","early","open","pool")])
