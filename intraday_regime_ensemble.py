"""Round 12: regime-conditioned mean reversion and trend, CatBoost/Ridge ensemble.
Paired leverage comparison using identical signals. Selection folds only.
No alerts, no orders, no holdout inspection.
"""
from itertools import product
import json
import math
import numpy as np
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from intraday_pro_research import load,FOLDS,COST,STRESS
from intraday_flow_research import minutes
from intraday_crv_research import MM,BUFFER
from mind_shot_15m import ASSETS,CAPITAL

REGIMES=("range_reversion","trend_continuation")
MODELS=("rules","cat_half","cat_quarter","ensemble_half","ensemble_quarter")
LEVERAGES=(20,50,100)
EXITS=tuple(product((2,3),(8,12),(1.25,2.0)))

def setup(f,x,m,d,regime):
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    if v<.8 or d*(p-o)<=0:return False
    if regime=="range_reversion":
        return a<25 and abs(e50-e200)/p<.012 and d*zp<-1.0 and d*(z-zp)>.15 and d*(r14-r14p)>0
    return a>=25 and x[18]>0 and x[19]>=0 and d*(p-e50)>0 and d*(p-prev)>0 and d*m[1]>0

def bracket(arr,i,d,atr,lev,cfg,cost):
    rr,hold,sl_atr=cfg
    first=i*15;end=first+hold*15
    entry=float(arr[first,0]);dist=sl_atr*atr/entry
    liq=1/lev-MM
    if not .0005<=dist<liq-BUFFER:return None
    # Hold the original bracket fixed for stress fees, rather than moving
    # targets after seeing an expensive execution scenario.
    target=rr*(dist+COST)+COST
    risk=dist+cost
    sl=entry*(1-d*dist);tp=entry*(1+d*target)
    liquidation=entry*(1-d*liq)
    last=end-1;price=arr[last,3];reason="TIME"
    for j in range(first,end):
        o,h,l,c,_,_=arr[j]
        if (d==1 and l<=liquidation) or (d==-1 and h>=liquidation):
            return (-1/lev-cost,risk,j,"LIQ_PROXY")
        if (d==1 and l<=sl) or (d==-1 and h>=sl):
            price=min(o,sl) if d==1 else max(o,sl);reason="SL";last=j;break
        if (d==1 and h>=tp) or (d==-1 and l<=tp):
            price=tp;reason="TP";last=j;break
    return float(d*(price-entry)/entry-cost),risk,last,reason

def portfolio(execution,ev,window,lev,cfg,cost,risk_pct=.01):
    a,b=window;hold=cfg[1]
    balance=peak=CAPITAL;dd=0.;skip=a*15;cool={};daily={};trades=[];margins=[]
    rejected=liq=tp=0
    for i,s,d,atr in sorted((i,s,d,atr) for s,items in ev.items() for i,d,atr in items if a<=i and i+hold<=b):
        rows,arr=execution[s];day=rows[i][0]//86400
        if i*15<skip or i*15<cool.get(s,0) or balance<=0 or daily.get(day,0)<=-CAPITAL*.03:continue
        result=bracket(arr,i,d,atr,lev,cfg,cost)
        if result is None:rejected+=1;continue
        ret,risk,last,reason=result
        remaining=max(0.,CAPITAL*.03+daily.get(day,0))
        notional=min(balance*risk_pct/risk,remaining/risk,min(balance,CAPITAL)/(1/lev+cost))
        if notional<=0:continue
        net=ret*notional
        balance+=net;peak=max(peak,balance);dd=max(dd,(peak-balance)/peak)
        trades.append(net);margins.append(notional/lev);liq+=reason=="LIQ_PROXY";tp+=reason=="TP"
        skip=last+1
        day=(rows[0][0]+last*60)//86400;daily[day]=daily.get(day,0)+net
        if reason in ("SL","LIQ_PROXY"):cool[s]=last+75
    n=len(trades);w=sum(t>0 for t in trades);gp=sum(t for t in trades if t>0);gl=-sum(t for t in trades if t<0)
    return dict(n=n,wins=w,win=round(100*w/max(n,1),2),net=round(balance-CAPITAL,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0),dd=round(dd*100,2),
                gp=round(gp,2),gl=round(gl,2),liq_proxy=liq,tp=tp,rejected_stop=rejected,
                avg_margin=round(sum(margins)/max(n,1),2))

def main():
    data,cs=load();execution={};eligible={r:{} for r in REGIMES}
    for s in ASSETS:
        rows,fs=data[s];arr,extra=minutes(s,rows);execution[s]=(rows,arr)
        for r in REGIMES:eligible[r][s]=[]
        for i,d,atr,x,*_ in cs[s]:
            m=extra.get(i-1)
            if m is None:continue
            ext=x+[d*m[0],d*m[1],d*m[2],d*m[3],d*m[4],100*d*m[5],100*d*m[6]]
            if not all(math.isfinite(v) for v in ext):continue
            for regime in REGIMES:
                if setup(fs[i-1],x,m,d,regime):eligible[regime][s].append((i,d,atr,ext))
    for k in REGIMES:print("REGIME_COUNTS",k,{s:len(v) for s,v in eligible[k].items()},flush=True)
    ranked=[]
    for regime,cfg in product(REGIMES,EXITS):
        candidates=eligible[regime];hold=cfg[1]
        def sample(window):
            a,b=window;xx=[];yy=[]
            for s,items in candidates.items():
                for i,d,atr,x in items:
                    if i<a or i+hold>b:continue
                    # Fit to the 20x control; evaluate same signals at all leverages.
                    r=bracket(execution[s][1],i,d,atr,20,cfg,COST)
                    if r is not None:xx.append(x);yy.append(r[0]/r[1])
            return np.asarray(xx),np.asarray(yy)
        fold_events=[]
        for fit,cal,val in FOLDS:
            x,y=sample(fit);xc,yc=sample(cal)
            available=len(y)>=100 and len(yc)>=30
            print("REGIME_FIT",regime,cfg,len(y),len(yc),available,flush=True)
            if available:
                cat=CatBoostRegressor(iterations=100,depth=4,learning_rate=.03,l2_leaf_reg=10,
                      random_seed=27,thread_count=2,verbose=False,allow_writing_files=False)
                cat.fit(x,y)
                scaler=StandardScaler().fit(x)
                ridge=Ridge(alpha=100.).fit(scaler.transform(x),y)
                raw=cat.predict(xc);ens=(raw+ridge.predict(scaler.transform(xc)))/2
                thresholds={"cat_half":np.quantile(raw,.5),"cat_quarter":np.quantile(raw,.75),
                            "ensemble_half":np.quantile(ens,.5),"ensemble_quarter":np.quantile(ens,.75)}
            a,b=val;ev={k:{s:[] for s in ASSETS} for k in MODELS}
            for s,items in candidates.items():
                seq=[it for it in items if a<=it[0] and it[0]+hold<=b]
                ev["rules"][s]=[(i,d,atr) for i,d,atr,x in seq]
                if not seq or not available:continue
                xx=np.asarray([it[3] for it in seq])
                raw=cat.predict(xx);ens=(raw+ridge.predict(scaler.transform(xx)))/2
                for k,th in thresholds.items():
                    scores=raw if k.startswith("cat_") else ens
                    ev[k][s]=[(i,d,atr) for (i,d,atr,x),p in zip(seq,scores) if p>=th]
            fold_events.append((val,ev))
        for mode,lev in product(MODELS,LEVERAGES):
            ff=[portfolio(execution,ev[mode],val,lev,cfg,COST) for val,ev in fold_events]
            ss=[portfolio(execution,ev[mode],val,lev,cfg,STRESS) for val,ev in fold_events]
            n=sum(m["n"] for m in ff);w=sum(m["wins"] for m in ff);win=100*w/max(n,1)
            net=sum(m["net"] for m in ff);gp=sum(m["gp"] for m in ff);gl=sum(m["gl"] for m in ff)
            robust=n>=90 and all(m["n"]>=30 and m["net"]>0 and m["pf"]>=1.5 and m["dd"]<=10 and m["liq_proxy"]==0 for m in ff) and all(m["net"]>0 and m["liq_proxy"]==0 for m in ss)
            row=dict(regime=regime,exit=cfg,mode=mode,leverage=lev,n=n,win=round(win,2),
                     net_sum=round(net,2),pf=round(gp/gl,3) if gl else (999 if gp else 0),
                     robust=robust,passed=robust and win>=70,folds=ff,stress=ss)
            ranked.append(row)
            print("TRIAL12",regime,cfg,mode,lev,n,round(win,2),round(net,2),robust,flush=True)
    ranked.sort(key=lambda t:(t["passed"],t["robust"],t["n"]>=90,all(m["net"]>0 for m in t["folds"]),t["net_sum"],t["win"]),reverse=True)
    report=dict(tested=len(ranked),qualified=sum(t["passed"] for t in ranked),economic_pass=sum(t["robust"] for t in ranked),
                positive_with_90=sum(t["n"]>=90 and t["net_sum"]>0 for t in ranked),
                top=ranked[:5],by_leverage={str(lev):next((t for t in ranked if t["leverage"]==lev),None) for lev in LEVERAGES},
                holdout="NOT EVALUATED",selection_risk=.01,
                limitation="Reused Binance selection folds, 1m traded-price liquidation proxy, same 20x-trained candidate signals; fixed brackets under stress costs; no live orders.")
    print("REPORT12",json.dumps(report),flush=True)
    with open("intraday_regime_report.json","w") as f:json.dump(report,f,indent=2)
    print("DECISION CANDIDATE_ONLY" if report["qualified"] else "DECISION NO_PASS",flush=True)

if __name__=="__main__":main()
