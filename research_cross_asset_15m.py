"""Cross-asset residual reversal, research only.
All historical data through Nov 10 are development data, not independent.
No holdout evaluation until a candidate is frozen and fresh data accrue.
"""
import json, math
from itertools import product
from statistics import mean, pstdev
from optimize_15m import TRAIN, VALID, features, simulate, qualifies
from optimize_futures_15m import get_prices,get_metrics,get_funding,context,COST,STRESS
from optimize_mtf_15m import higher
from mind_shot_15m import ASSETS

def main():
    data={}; ctx={}; trend={}
    for s in ASSETS:
        rows=get_prices(s)
        data[s]=(rows,features(rows))
        ctx[s]=context(rows,get_metrics(s),get_funding(s))
        trend[s]=higher(rows,14400)
        coverage=sum(x is not None for x in ctx[s][TRAIN[0]:VALID[1]])/(VALID[1]-TRAIN[0])
        print("COVERAGE",s,coverage,flush=True)
        if coverage<.85:raise RuntimeError("Missing derivatives data")
    btc,eth=ASSETS
    if any(a[0]!=b[0] for a,b in zip(data[btc][0],data[eth][0])):raise RuntimeError("Unaligned assets")
    # Residual of ETH versus BTC, rolling beta estimated exclusively on prior returns.
    p=[math.log(c[4]) for c in data[btc][0][:VALID[1]]]
    q=[math.log(c[4]) for c in data[eth][0][:VALID[1]]]
    x=[0]+[b-a for a,b in zip(p,p[1:])]
    y=[0]+[b-a for a,b in zip(q,q[1:])]
    residual=[None]*len(p)
    for i in range(193,len(p)):
        a=x[i-192:i];b=y[i-192:i];ma=mean(a);mb=mean(b)
        var=sum((v-ma)**2 for v in a)
        if var<=1e-12:continue
        beta=max(.25,min(3.,sum((v-ma)*(w-mb) for v,w in zip(a,b))/var))
        residual[i]=y[i]-beta*x[i]
    z=[None]*len(p)
    for i in range(260,len(p)):
        old=residual[i-64:i]
        if residual[i] is None or any(v is None for v in old):continue
        sd=pstdev(old)
        if sd>1e-9:z[i]=(residual[i]-mean(old))/sd
    ranked=[]
    for threshold,gate,sl,rr,hold in product((1.5,2.0),("flow","trend"),(1.5,2.5),(.75,1.25),(8,12)):
        ev={s:[] for s in ASSETS}
        for i in range(261,VALID[1]-1):
            f=data[eth][1][i];c=ctx[eth][i];h=trend[btc][i]
            if f is None or c is None or h is None or z[i] is None or z[i-1] is None:continue
            d=1 if z[i-1]<-threshold and z[i]>z[i-1] and f[14]>f[11] else -1 if z[i-1]>threshold and z[i]<z[i-1] and f[14]<f[11] else 0
            if not d or d*c[4]>.0003:continue
            if gate=="flow" and (d*math.log(c[3])<=0 or c[1]>.005):continue
            if gate=="trend" and h[0]!=d:continue
            ev[eth].append((i+1,d,f[3]))
        def run(w,cost):
            # Do not allow trades whose full horizon crosses split boundary.
            e={s:[v for v in ev[s] if v[0]+hold<=w[1]] for s in ASSETS}
            return simulate(data,e,(eth,),w,sl,rr,hold,cost=cost)
        tr=run(TRAIN,COST);va=run(VALID,COST);stress=run(VALID,STRESS)
        ok=qualifies(tr,60,60) and qualifies(va,30,70) and stress["net"]>0
        ranked.append(dict(cfg=[threshold,gate,sl,rr,hold],train=tr,validation=va,stress=stress,qualified=ok))
    ranked.sort(key=lambda r:(r["qualified"],r["validation"]["n"]>=30,r["validation"]["net"]),reverse=True)
    print("REPORT_CROSS",json.dumps(dict(tested=len(ranked),qualified=sum(r["qualified"] for r in ranked),top=ranked[:5],holdout="NOT EVALUATED")),flush=True)
    print("DECISION", "FREEZE_FOR_FUTURE_DATA" if ranked[0]["qualified"] else "NO_PASS",flush=True)
if __name__=="__main__":main()
