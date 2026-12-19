"""Round 6: entry zones and two partial exits, conservative OHLC execution."""
from __future__ import annotations
from itertools import product
import json
import math
from optimize_15m import TRAIN,VALID,TEST,features,qualifies
from optimize_futures_15m import get_prices,get_metrics,get_funding,context,COST,STRESS
from optimize_mtf_15m import higher
from optimize_ml_15m import vector,Model,calibrate,logistic,FIT_END,CAL
from mind_shot_15m import ASSETS,CAPITAL

# Offset from signal close in ATR; stop ATR; TP1/TP2 in R; max holding bars; move stop after TP1.
CONFIGS=((.25,2.5,.75,1.5,16,False),(.5,2.5,.75,1.5,16,True),
         (.25,2.5,1.,2.,24,True),(.5,3.5,.75,1.5,24,False))
EXPIRY=4
THRESHOLDS=(.50,.55,.60,.65,.70)
SCOPES=[(s,) for s in ASSETS]+[tuple(ASSETS)]

def execution(rows,i,d,atr,cfg,cost):
    offset,stop,r1,r2,hold,be=cfg
    close=rows[i-1][4]
    # Zone is displayed as close minus 0..offset ATR for long, reverse for short.
    # Research uses only one predetermined limit at the far edge, never best fill.
    entry=close-d*offset*atr
    dist=stop*atr
    if entry<=0 or not .001<=dist/entry<=.05 or r1*dist/entry<=cost*1.25:
        return None,i
    sl=entry-d*dist;tp1=entry+d*r1*dist;tp2=entry+d*r2*dist
    filled=None
    for j in range(i,i+EXPIRY):
        _,o,h,l,c,_=rows[j]
        if (d==1 and l<=entry) or (d==-1 and h>=entry):
            filled=j;break
    if filled is None:return None,i+EXPIRY-1
    # No better price credited on gap fills. No target credited on fill bar:
    # OHLC cannot prove target occurred after the limit entry.
    _,o,h,l,c,_=rows[filled]
    if (d==1 and l<=sl) or (d==-1 and h>=sl):
        px=min(o,sl) if d==1 else max(o,sl)
        return (d*(px-entry)/entry-cost,dist/entry,False,False,True),filled
    half=False;gross=0.;remaining=1.
    last=filled+hold-1
    for j in range(filled+1,last+1):
        _,o,h,l,c,_=rows[j]
        if (d==1 and l<=sl) or (d==-1 and h>=sl):
            px=min(o,sl) if d==1 else max(o,sl)
            gross+=remaining*d*(px-entry)/entry
            return (gross-cost,dist/entry,half,False,True),j
        if not half and ((d==1 and h>=tp1) or (d==-1 and l<=tp1)):
            half=True;remaining=.5;gross+=.5*d*(tp1-entry)/entry
            # A tighter stop becomes active only on the next bar.
            if be:sl=entry
        if half and ((d==1 and h>=tp2) or (d==-1 and l<=tp2)):
            gross+=remaining*d*(tp2-entry)/entry
            return (gross-cost,dist/entry,True,True,False),j
    gross+=remaining*d*(rows[last][4]-entry)/entry
    return (gross-cost,dist/entry,half,False,False),last

def portfolio(rows,events,scope,window,cfg,cost):
    start,end=window;hold=cfg[4]
    candidates=sorted((i,s,d,atr) for s in scope for i,d,atr in events[s]
                      if start<=i and i+EXPIRY+hold<=end)
    equity=peak=CAPITAL;dd=0.;trades=[];skip=start;cool={};daily={};t1=t2=expired=0
    for i,s,d,atr in candidates:
        if i<skip or i<cool.get(s,0) or daily.get(rows[s][i][0]//86400,0)<=-CAPITAL*.03:continue
        outcome,last=execution(rows[s],i,d,atr,cfg,cost)
        skip=last+1
        if outcome is None:expired+=1;continue
        ret,dist,first,second,stopped=outcome
        notional=min(equity*.01/(dist+cost),equity*1.5)
        net=ret*notional
        equity+=net;peak=max(peak,equity);dd=max(dd,(peak-equity)/peak)
        trades.append(net);t1+=first;t2+=second
        day=rows[s][last][0]//86400;daily[day]=daily.get(day,0)+net
        if stopped:cool[s]=last+5
        if equity<=0:break
    n=len(trades);w=sum(t>0 for t in trades);p=w/n if n else 0
    gp=sum(t for t in trades if t>0);gl=-sum(t for t in trades if t<0)
    low=(p+1.96**2/(2*n)-1.96*math.sqrt(p*(1-p)/n+1.96**2/(4*n*n)))/(1+1.96**2/n) if n else 0
    return dict(n=n,wins=w,win=round(p*100,2),wilson_low=round(low*100,2),net=round(equity-CAPITAL,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0),dd=round(dd*100,2),tp1=t1,tp2=t2,unfilled=expired)

def main():
    rows={};cs={}
    for s in ASSETS:
        r=get_prices(s);rows[s]=r;fs=features(r)
        h1=higher(r,3600);h4=higher(r,14400);ctx=context(r,get_metrics(s),get_funding(s))
        cov=[round(100*sum(c is not None for c in ctx[a:b])/(b-a),2) for a,b in (TRAIN,VALID,TEST)]
        print("COVERAGE",s,cov,flush=True)
        if min(cov)<85:raise RuntimeError("Insufficient derivatives coverage")
        cs[s]=[(i+1,d,f[3],x) for i,f in enumerate(fs[:-1])
               for d in (1,-1) if (x:=vector(f,h1[i],h4[i],ctx[i],d,s)) is not None]
    def labeled(window,cfg):
        a,b=window;out=[]
        for s,items in cs.items():
            for i,d,atr,x in items:
                if not a<=i or i+EXPIRY+cfg[4]>b:continue
                result,_=execution(rows[s],i,d,atr,cfg,COST)
                # Model predicts a net win conditional on fill, not TP1 touch.
                if result is not None:out.append((x,int(result[0]>0)))
        return out
    def scores(model,cal,window,cfg):
        a,b=window;u,v=cal;out={}
        for s,items in cs.items():
            best={}
            for i,d,atr,x in items:
                if not a<=i or i+EXPIRY+cfg[4]>b:continue
                p=logistic(u*model.score(x)+v)
                if i not in best or p>best[i][0]:best[i]=(p,d,atr)
            out[s]=[(i,p,d,atr) for i,(p,d,atr) in sorted(best.items())]
        return out
    def events(scored,threshold):
        return {s:[(i,d,atr) for i,p,d,atr in items if p>=threshold] for s,items in scored.items()}
    ranked=[]
    for cfg in CONFIGS:
        fit=labeled((TRAIN[0],FIT_END),cfg);caldata=labeled(CAL,cfg)
        if min(len(fit),len(caldata))<200 or min(len({y for x,y in fit}),len({y for x,y in caldata}))<2:continue
        for reg in (.001,.02):
            model=Model().fit(fit,reg);cal=calibrate(model,caldata)
            scored=scores(model,cal,VALID,cfg)
            for threshold,scope in product(THRESHOLDS,SCOPES):
                m=portfolio(rows,events(scored,threshold),scope,VALID,cfg,COST)
                params=dict(zone_exit=cfg,reg=reg,threshold=threshold,scope=scope,fit_n=len(fit),cal_n=len(caldata))
                ranked.append((params,m,model,cal))
    ranked.sort(key=lambda t:(qualifies(t[1],30),t[1]["n"]>=30,t[1]["net"]>0,t[1]["win"],t[1]["net"]),reverse=True)
    viable=[t for t in ranked if qualifies(t[1],30)]
    print("SWEEP6",json.dumps(dict(configurations=len(ranked),validation_pass=len(viable))),flush=True)
    print("TOP_VALIDATION6",json.dumps([dict(config=c,validation=m) for c,m,_,_ in ranked[:5]]),flush=True)
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,m,model,cal=max(viable,key=lambda t:(t[1]["net"],t[1]["wilson_low"]))
    cfg=c["zone_exit"];ev=events(scores(model,cal,TEST,cfg),c["threshold"])
    te=portfolio(rows,ev,c["scope"],TEST,cfg,COST);stress=portfolio(rows,ev,c["scope"],TEST,cfg,STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.
    print("LOCKED_RESULT6",json.dumps(dict(config=c,validation=m,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
