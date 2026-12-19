"""Round 3: causal multi-timeframe research; never sends or executes orders."""
from __future__ import annotations
from bisect import bisect_right
from itertools import product
import json
from optimize_15m import TRAIN,VALID,TEST,features,simulate,qualifies
from optimize_futures_15m import get_prices,get_metrics,get_funding,context,gate,COST,STRESS
from mind_shot_15m import ASSETS,STEP
from mind_shot.indicators import ema

def higher(rows,seconds):
    buckets={}
    for c in rows:
        t=c[0]//seconds*seconds
        buckets.setdefault(t,[]).append(c)
    result=[]
    for t,cs in sorted(buckets.items()):
        if len(cs)!=seconds//STEP or cs[0][0]!=t or cs[-1][0]!=t+seconds-STEP:
            continue
        result.append((t+seconds,cs[0][1],max(c[2] for c in cs),min(c[3] for c in cs),cs[-1][4]))
    p=[c[4] for c in result]
    fast=ema(p,12); slow=ema(p,26)
    vals=[]
    for i,c in enumerate(result):
        if i<30 or fast[i] is None or slow[i] is None or fast[i-2] is None:
            vals.append(None);continue
        hi=max(x[2] for x in result[i-10:i]);lo=min(x[3] for x in result[i-10:i])
        direction=1 if c[4]>fast[i]>slow[i] and fast[i]>fast[i-2] else -1 if c[4]<fast[i]<slow[i] and fast[i]<fast[i-2] else 0
        vals.append((direction,fast[i],slow[i],hi,lo))
    times=[x[0] for x in result]
    out=[]
    for c in rows:
        # A higher-timeframe bar is available only at its close.
        i=bisect_right(times,c[0]+STEP)-1
        out.append(vals[i] if i>=0 else None)
    return out

def entry(f,h1,h4,ctx,family,bias,filter_mode,vol):
    if f is None or h1 is None or h4 is None or ctx is None:return 0
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    d1,fast,slow,hhi,hlo=h1;d4=h4[0]
    if v<vol:return 0
    if family=="pullback":
        long=r14p<48 and r14>r14p and p>o and p>e50
        short=r14p>52 and r14<r14p and p<o and p<e50
    elif family=="reclaim":
        long=l<vwap and prev<vwap and p>vwap and p>o
        short=h>vwap and prev>vwap and p<vwap and p<o
    elif family=="structure_sweep":
        long=l<lo and p>lo and p>o
        short=h>hi and p<hi and p<o
    else:
        long=p>hi and p>o and a>=18
        short=p<lo and p<o and a>=18
    d=1 if long and not short else -1 if short and not long else 0
    if not d:return 0
    if bias=="aligned" and not(d==d1==d4):return 0
    if bias=="four_hour" and not(d==d4 and d1!=-d):return 0
    if bias=="one_hour" and not(d==d1 and d4!=-d):return 0
    if filter_mode=="funding":
        return d if d*ctx[4]<=.0002 else 0
    if filter_mode=="flow":
        return d if gate(d,ctx,"flow_confirm",1.05) else 0
    if filter_mode=="crowd":
        return d if gate(d,ctx,"crowd_fade",1.05) else 0
    return d

def main():
    data={}; extra={}
    for s in ASSETS:
        rows=get_prices(s)
        data[s]=(rows,features(rows))
        ctx=context(rows,get_metrics(s),get_funding(s))
        h1=higher(rows,3600);h4=higher(rows,14400)
        extra[s]=(h1,h4,ctx)
        cov=[round(100*sum(c is not None for c in ctx[a:b])/(b-a),2) for a,b in (TRAIN,VALID,TEST)]
        print("COVERAGE",s,cov,flush=True)
        if min(cov)<85:raise RuntimeError("Insufficient derivatives coverage")
    scopes=[(s,) for s in ASSETS]+[tuple(ASSETS)]
    ranked=[];diagnostic=[];count=0;tp=0
    def make_events(family,bias,mode,vol):
        return {s:[(i+1,d,f[3]) for i,f in enumerate(fs[:-1])
                   if (d:=entry(f,extra[s][0][i],extra[s][1][i],extra[s][2][i],family,bias,mode,vol))]
                for s,(_,fs) in data.items()}
    for family,bias,mode,vol in product(("pullback","reclaim","structure_sweep","breakout"),("aligned","four_hour","one_hour"),("none","funding","flow","crowd"),(.8,1.2)):
        ev=make_events(family,bias,mode,vol)
        for sl,rr,hold,scope in product((1.5,2.5,3.5),(.5,.75,1.,1.5),(8,16),scopes):
            count+=1
            cfg=dict(family=family,bias=bias,mode=mode,vol=vol,sl=sl,rr=rr,hold=hold,scope=scope)
            tr=simulate(data,ev,scope,TRAIN,sl,rr,hold,cost=COST)
            if tr["n"]>=60:diagnostic.append((cfg,tr))
            if not qualifies(tr,60,60):continue
            tp+=1
            va=simulate(data,ev,scope,VALID,sl,rr,hold,cost=COST)
            ranked.append((cfg,tr,va))
    print("SWEEP3",json.dumps(dict(configurations=count,train_pass=tp,validation_candidates=len(ranked))),flush=True)
    diagnostic.sort(key=lambda x:(x[1]["net"]>0,x[1]["win"],x[1]["net"]),reverse=True)
    print("TRAIN_DIAGNOSTIC3",json.dumps([dict(config=c,train=t) for c,t in diagnostic[:5]]),flush=True)
    viable=[x for x in ranked if qualifies(x[2],30)]
    ranked.sort(key=lambda x:(qualifies(x[2],30),x[2]["net"]>0,x[2]["n"]>=30,x[2]["win"],x[2]["net"]),reverse=True)
    print("TOP_VALIDATION3",json.dumps([dict(config=c,train=t,validation=v) for c,t,v in ranked[:5]]),flush=True)
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,tr,va=max(viable,key=lambda x:(x[2]["net"],x[2]["wilson_low"]))
    ev=make_events(c["family"],c["bias"],c["mode"],c["vol"])
    args=(data,ev,c["scope"],TEST,c["sl"],c["rr"],c["hold"])
    te=simulate(*args,cost=COST);stress=simulate(*args,cost=STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.0
    print("LOCKED_RESULT3",json.dumps(dict(config=c,train=tr,validation=va,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
