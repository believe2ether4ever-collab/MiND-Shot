"""Round 11: causal taker-volume flow features and 1m execution.
Binance archive selection folds only. No orders, alerts, or holdout evaluation.
Historical mark-price, actual liquidations and tick-level volume profile unavailable.
"""
from itertools import product
import json
import math
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import optimize_futures_15m as archive
from intraday_pro_research import load,FOLDS,HOLDOUT,START,COST,STRESS
from intraday_crv_research import MM,BUFFER,LEV,RATIOS,HOLDS,STOPS
from mind_shot_15m import ASSETS,CAPITAL,STEP

FAMILIES=("flow_trend","oi_squeeze","absorption","profile_reclaim")
FILTERS=("rules_only","ml_top_half","ml_top_quarter")

def minutes(s,rows):
    start=archive.BEGIN
    end=rows[HOLDOUT[0]][0]
    out={}
    for month in archive.month_keys():
        for r in archive.archive(f"monthly/klines/{s}/1m/{s}-1m-{month}.zip"):
            try:
                t=archive.stamp(r[0]);o,h,l,c,v=map(float,r[1:6]);buy=float(r[9])
            except (ValueError,IndexError):continue
            if start<=t<end and all(math.isfinite(x) for x in (o,h,l,c,v,buy)) and min(o,h,l,c)>0 and 0<=buy<=v+1e-8:
                out[t]=(o,h,l,c,v,buy)
    expected=(end-start)//60
    missing=sum(t not in out for t in range(start,end,60))
    print("MINUTE_COVERAGE",s,expected-missing,expected,flush=True)
    if missing:raise RuntimeError(f"{s}: {missing} missing or invalid minute bars")
    arr=np.asarray([out[t] for t in range(start,end,60)],dtype=np.float64)
    # Verify execution candles agree with 15m source on open/high/low/close.
    g=arr.reshape(-1,15,6)
    agg=np.column_stack((g[:,0,0],g[:,:,1].max(axis=1),g[:,:,2].min(axis=1),g[:,-1,3]))
    ref=np.asarray([r[1:5] for r in rows[:HOLDOUT[0]]])
    if not np.allclose(agg,ref,rtol=1e-7,atol=1e-8):
        raise RuntimeError(f"{s}: 1m and 15m OHLC mismatch")
    delta=2*arr[:,5]-arr[:,4]
    cd=np.concatenate(([0.],np.cumsum(delta)))
    cv=np.concatenate(([0.],np.cumsum(arr[:,4])))
    def flow(end,n):
        return float((cd[end]-cd[end-n])/max(cv[end]-cv[end-n],1e-12))
    extras={}
    for i in range(START,HOLDOUT[0]-1):
        end=(i+1)*15
        if end<240:continue
        # Rolling normalized changes in CVD, not a single exchange-wide CVD.
        a,b,c,d=(flow(end,n) for n in (3,15,60,240))
        prior=flow(end-15,15)
        # Approximate 4h volume profile: allocate each minute's volume to
        # its typical price, not true trade-at-price data.
        p=arr[end-1,3]
        hist=arr[end-240:end]
        width=max(p*.001,1e-9)
        bins=np.floor((hist[:,1]+hist[:,2]+hist[:,3])/3/width).astype(np.int64)
        keys,idx=np.unique(bins,return_inverse=True)
        weights=np.bincount(idx,weights=hist[:,4])
        poc=(keys[int(weights.argmax())]+.5)*width
        last3=(arr[end-1,3]-arr[end-3,0])/p
        extras[i]=(a,b,c,d,prior,(p-poc)/p,last3,poc)
    return arr,extras

def family_ok(f,x,m,d,family):
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    shortflow,flow15,flow60,flow240,prior,pocdist,last3,poc=m
    oi=x[22];oi1=x[23]  # 15m / 1h OI changes, percentage points
    if v<.8 or d*last3<=0:return False
    if family=="flow_trend":
        return d*(p-e50)>0 and d*flow15>.08 and d*flow60>0 and oi>0
    if family=="oi_squeeze":
        return oi1<-.15 and d*(p-prev)>0 and d*flow15>.05 and d*shortflow>0
    if family=="absorption":
        sweep=(l<lo and p>lo) if d==1 else (h>hi and p<hi)
        return sweep and d*prior<0 and d*shortflow>.05
    # Volume profile reclaim and fresh directional taker flow.
    return d*(p-poc)>0 and d*(prev-poc)<=0 and d*flow15>0 and d*shortflow>0

def bracket(arr,i,d,atr,cfg,cost):
    lev,rr,hold,sl_atr=cfg
    first=i*15;end=first+hold*15
    entry=float(arr[first,0]);dist=sl_atr*atr/entry
    liq=1/lev-MM
    if not .0005<=dist<liq-BUFFER:return None
    risk=dist+cost;target=rr*risk+cost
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
    return (float(d*(price-entry)/entry-cost),risk,last,reason)

def portfolio(data,events,window,cfg,cost,risk_pct):
    a,b=window;lev,rr,hold,sl=cfg
    candidates=sorted((i,s,d,atr) for s,items in events.items() for i,d,atr in items if a<=i and i+hold<=b)
    balance=peak=CAPITAL;dd=0.;skip=a*15;cool={};daily={};trades=[];margins=[];liqs=tp=0
    for i,s,d,atr in candidates:
        rows,arr=data[s]
        day=rows[i][0]//86400
        if i*15<skip or i*15<cool.get(s,0) or balance<=0 or daily.get(day,0)<=-CAPITAL*.03:continue
        r=bracket(arr,i,d,atr,cfg,cost)
        if r is None:continue
        ret,risk,last,reason=r
        remaining=max(0.,CAPITAL*.03+daily.get(day,0))
        notional=min(balance*risk_pct/risk,remaining/risk,min(balance,CAPITAL)/(1/lev+cost))
        if notional<=0:continue
        net=ret*notional;balance+=net;peak=max(peak,balance);dd=max(dd,(peak-balance)/peak)
        trades.append(net);margins.append(notional/lev);liqs+=reason=="LIQ_PROXY";tp+=reason=="TP"
        skip=last+1
        day=(rows[0][0]+last*60)//86400;daily[day]=daily.get(day,0)+net
        if reason in ("SL","LIQ_PROXY"):cool[s]=last+75
    n=len(trades);w=sum(t>0 for t in trades);gp=sum(t for t in trades if t>0);gl=-sum(t for t in trades if t<0)
    return dict(n=n,wins=w,win=round(100*w/max(n,1),2),net=round(balance-CAPITAL,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0),dd=round(dd*100,2),liq_proxy=liqs,tp=tp,
                gp=round(gp,2),gl=round(gl,2),avg_margin=round(sum(margins)/max(n,1),2),
                wins_50=sum(t>=50 for t in trades),wins_100=sum(t>=100 for t in trades))

def main():
    data,cs=load();execution={};eligible={k:{} for k in FAMILIES}
    for s in ASSETS:
        rows,fs=data[s];arr,extra=minutes(s,rows);execution[s]=(rows,arr)
        for k in FAMILIES:eligible[k][s]=[]
        for i,d,atr,x,*_ in cs[s]:
            m=extra.get(i-1)
            if m is None:continue
            ext=x+[d*m[0],d*m[1],d*m[2],d*m[3],d*m[4],100*d*m[5],100*d*m[6]]
            if not all(math.isfinite(v) for v in ext):continue
            for k in FAMILIES:
                if family_ok(fs[i-1],x,m,d,k):eligible[k][s].append((i,d,atr,ext))
    for k in FAMILIES:print("FLOW_SETUPS",k,{s:len(v) for s,v in eligible[k].items()},flush=True)
    ranked=[]
    for family,cfg in product(FAMILIES,product(LEV,RATIOS,HOLDS,STOPS)):
        candidates=eligible[family];hold=cfg[2]
        folds={k:[] for k in FILTERS};stress={k:[] for k in FILTERS}
        def sample(window):
            a,b=window;xx=[];yy=[]
            for s,items in candidates.items():
                for i,d,atr,x in items:
                    if i<a or i+hold>b:continue
                    r=bracket(execution[s][1],i,d,atr,cfg,COST)
                    if r is not None:xx.append(x);yy.append(r[0]/r[1])
            return np.asarray(xx),np.asarray(yy)
        for fit,cal,val in FOLDS:
            x,y=sample(fit);xc,yc=sample(cal);model=None
            if len(y)>=100 and len(yc)>=30:
                scaler=StandardScaler().fit(x)
                model=Ridge(alpha=100.).fit(scaler.transform(x),y)
                raw=model.predict(scaler.transform(xc))
                thresholds={"ml_top_half":float(np.quantile(raw,.5)),"ml_top_quarter":float(np.quantile(raw,.75))}
            a,b=val;ev={k:{s:[] for s in ASSETS} for k in FILTERS}
            for s,items in candidates.items():
                seq=[it for it in items if a<=it[0] and it[0]+hold<=b]
                ev["rules_only"][s]=[(i,d,atr) for i,d,atr,x in seq]
                if not seq or model is None:continue
                scores=model.predict(scaler.transform(np.asarray([it[3] for it in seq])))
                for k,th in thresholds.items():
                    ev[k][s]=[(i,d,atr) for (i,d,atr,x),p in zip(seq,scores) if p>=th]
            for k in FILTERS:
                folds[k].append(portfolio(execution,ev[k],val,cfg,COST,.01))
                stress[k].append(portfolio(execution,ev[k],val,cfg,STRESS,.01))
        for k in FILTERS:
            ff=folds[k];ss=stress[k];n=sum(m["n"] for m in ff);w=sum(m["wins"] for m in ff);win=100*w/max(n,1)
            net=sum(m["net"] for m in ff);gp=sum(m["gp"] for m in ff);gl=sum(m["gl"] for m in ff)
            robust=n>=90 and all(m["n"]>=30 and m["net"]>0 and m["pf"]>=1.5 and m["dd"]<=10 and m["liq_proxy"]==0 for m in ff) and all(m["net"]>0 and m["liq_proxy"]==0 for m in ss)
            passed=robust and win>=70
            row=dict(family=family,cfg=cfg,filter=k,n=n,win=round(win,2),net_sum=round(net,2),
                     pf=round(gp/gl,3) if gl else (999 if gp else 0),robust=robust,passed=passed,folds=ff,stress=ss)
            ranked.append(row)
            print("TRIAL11",family,cfg,k,n,round(win,2),round(net,2),robust,passed,flush=True)
    ranked.sort(key=lambda t:(t["passed"],t["robust"],t["n"]>=90,all(m["net"]>0 for m in t["folds"]),t["net_sum"],t["win"]),reverse=True)
    report=dict(tested=len(ranked),qualified=sum(t["passed"] for t in ranked),economic_pass=sum(t["robust"] for t in ranked),
                positive_with_90=sum(t["n"]>=90 and t["net_sum"]>0 for t in ranked),top=ranked[:5],
                holdout="NOT EVALUATED",selection_risk=.01,
                limitation="1m OHLC liquidation proxy; approximate volume profile; Binance selection folds reused; no actual liquidation or order book history")
    print("REPORT11",json.dumps(report),flush=True)
    with open("intraday_flow_report.json","w") as f:json.dump(report,f,indent=2)
    print("DECISION CANDIDATE_ONLY" if report["qualified"] else "DECISION NO_PASS",flush=True)

if __name__=="__main__":main()
