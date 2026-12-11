"""Round 10: rule-first setups plus optional conditional ML confirmation.
All folds are research/selection data previously used. Locked holdout untouched.
No orders, notifications or production state changes.
"""
from itertools import product
import json
import math
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from intraday_pro_research import load,FOLDS,COST,STRESS
from intraday_crv_research import bracket,portfolio,LEV,RATIOS,HOLDS,STOPS,RISK
from mind_shot_15m import ASSETS

FAMILIES=("sweep","vwap_reclaim","trend_pullback")
FILTERS=("rules_only","ml_top_half","ml_top_quarter")
def setup(f,d,family):
    if f is None:return False
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    if v<.8 or d*(p-o)<=0:return False
    if family=="sweep":
        return (l<lo and p>lo) if d==1 else (h>hi and p<hi)
    if family=="vwap_reclaim":
        return (prev<vwap and l<vwap<p) if d==1 else (prev>vwap and h>vwap>p)
    return (p>e50 and r14p<50 and r14>r14p) if d==1 else (p<e50 and r14p>50 and r14<r14p)

def main():
    data,cs=load()
    eligible={}
    for family in FAMILIES:
        eligible[family]={s:[it for it in cs[s] if setup(data[s][1][it[0]-1],it[1],family)] for s in ASSETS}
        print("SETUP_COUNTS",family,{s:len(items) for s,items in eligible[family].items()},flush=True)
    ranked=[]
    for family,cfg in product(FAMILIES,product(LEV,RATIOS,HOLDS,STOPS)):
        candidates=eligible[family];hold=cfg[2]
        folds={k:[] for k in FILTERS};stress={k:[] for k in FILTERS}
        counts=[]
        def sample(window):
            a,b=window;xx=[];yy=[]
            for s,items in candidates.items():
                for i,d,atr,x,*_ in items:
                    if i<a or i+hold>b:continue
                    r=bracket(data[s][0],i,d,atr,cfg,COST)
                    if r is not None:
                        xx.append(x);yy.append(r[0]/r[1])
            return np.asarray(xx),np.asarray(yy)
        for fit,cal,val in FOLDS:
            x,y=sample(fit);xc,yc=sample(cal)
            model=None;thresholds={}
            if len(y)>=100 and len(yc)>=30:
                scaler=StandardScaler().fit(x)
                model=Ridge(alpha=100.).fit(scaler.transform(x),y)
                raw=model.predict(scaler.transform(xc))
                thresholds={"ml_top_half":float(np.quantile(raw,.5)),
                            "ml_top_quarter":float(np.quantile(raw,.75))}
            a,b=val
            ev={k:{s:[] for s in ASSETS} for k in FILTERS}
            raw_count=0
            for s,items in candidates.items():
                seq=[it for it in items if a<=it[0] and it[0]+hold<=b]
                raw_count+=len(seq)
                ev["rules_only"][s]=[(i,d,atr) for i,d,atr,*_ in seq]
                if not seq or model is None:continue
                scores=model.predict(scaler.transform(np.asarray([it[3] for it in seq])))
                for k,th in thresholds.items():
                    ev[k][s]=[(i,d,atr) for (i,d,atr,*_),p in zip(seq,scores) if p>=th]
            counts.append(dict(raw=raw_count,fit=len(y),cal=len(yc),ml_available=model is not None))
            for k in FILTERS:
                folds[k].append(portfolio(data,ev[k],val,cfg,COST,.01))
                stress[k].append(portfolio(data,ev[k],val,cfg,STRESS,.01))
        for k in FILTERS:
            ff=folds[k];ss=stress[k]
            n=sum(m["n"] for m in ff);wins=sum(m["wins"] for m in ff)
            win=100*wins/max(n,1);net=sum(m["net"] for m in ff)
            # Original 70% goal retained; separate economic screen for asymmetric exits.
            robust=n>=90 and all(m["n"]>=30 and m["net"]>0 and m["pf"]>=1.5 and m["dd"]<=10 and m["liq_proxy"]==0 for m in ff) and all(m["net"]>0 and m["liq_proxy"]==0 for m in ss)
            passed=robust and win>=70
            row=dict(family=family,cfg=cfg,filter=k,n=n,win=round(win,2),net_sum=round(net,2),
                     robust=robust,passed=passed,folds=ff,stress=ss,setup_counts=counts)
            ranked.append(row)
            print("TRIAL10",family,cfg,k,n,round(win,2),round(net,2),robust,passed,flush=True)
    ranked.sort(key=lambda t:(t["passed"],t["robust"],t["n"]>=90,
                 all(m["net"]>0 for m in t["folds"]),t["net_sum"],t["win"]),reverse=True)
    report=dict(tested=len(ranked),qualified=sum(t["passed"] for t in ranked),
                economic_pass=sum(t["robust"] for t in ranked),
                top=ranked[:5],positive_with_90=sum(t["n"]>=90 and t["net_sum"]>0 for t in ranked),
                holdout="NOT EVALUATED",selection_risk=.01,
                limitation="OHLC liquidation proxy; Binance research only; reused validation folds")
    print("REPORT10",json.dumps(report),flush=True)
    with open("intraday_rule_report.json","w") as f:json.dump(report,f,indent=2)
    print("DECISION CANDIDATE_ONLY" if report["qualified"] else "DECISION NO_PASS",flush=True)

if __name__=="__main__":main()
