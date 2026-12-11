"""Round 13: exact frozen round-4 audit and one-time reserved holdout.
New exits/limit orders are diagnostics ONLY on the old selection period.
Do not optimize on the resulting holdout. No alerts, orders, or state writes.
"""
import json
import math
from collections import defaultdict
from datetime import datetime,timezone
from optimize_15m import TRAIN,VALID,TEST,features,simulate
from optimize_futures_15m import get_prices,get_metrics,get_funding,context,COST,STRESS
from optimize_mtf_15m import higher
from optimize_ml_15m import Model,calibrate,logistic,vector,outcome,FIT_END,CAL
from mind_shot_15m import ASSETS,CAPITAL,STEP

EXPECTED=dict(n=46,wins=30,win=65.22,net=19.33,pf=1.157,dd=3.09)
SL=2.5
HOLD=16
THRESHOLD=.55
REG=.02

def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()

def metric(trades):
    n=len(trades);w=sum(t["net"]>0 for t in trades)
    gp=sum(t["net"] for t in trades if t["net"]>0);gl=-sum(t["net"] for t in trades if t["net"]<0)
    return dict(n=n,wins=w,win=round(100*w/max(n,1),2),net=round(gp-gl,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0))

def original_trace(data,ev,window,cost):
    a,b=window;balance=CAPITAL;skip=a;cool={};daily={};trades=[]
    for i,s,d,atr in sorted((i,s,d,atr) for s,items in ev.items() for i,d,atr in items if a<=i<b):
        rows=data[s][0]
        if i<skip or i<cool.get(s,0) or daily.get(rows[i][0]//86400,0)<=-CAPITAL*.03:continue
        entry=rows[i][1];dist=SL*atr
        if not .001<=dist/entry<=.05 or balance<=0 or dist/entry<=cost*1.25:continue
        notional=min(balance*.01/(dist/entry+cost),balance*1.5)
        sl=entry-d*dist;tp=entry+d*dist
        last=min(i+HOLD-1,b-1);price=rows[last][4];reason="TIME"
        for j in range(i,last+1):
            _,o,h,l,c,_=rows[j]
            if (d==1 and l<=sl) or (d==-1 and h>=sl):
                price=min(o,sl) if d==1 else max(o,sl);reason="SL";last=j;break
            if (d==1 and h>=tp) or (d==-1 and l<=tp):
                price=tp;reason="TP";last=j;break
        net=notional*(d*(price-entry)/entry-cost)
        balance+=net;skip=last+1
        day=rows[last][0]//86400;daily[day]=daily.get(day,0)+net
        if reason=="SL":cool[s]=last+5
        f=data[s][1][i-1]
        trades.append(dict(symbol=s,side="LONG" if d==1 else "SHORT",net=net,
                           regime="ADX>=25" if f[0]>=25 else "ADX<25",
                           vwap="aligned" if d*(f[14]-f[4])>0 else "against",
                           reason=reason))
    return trades

def groups(trades):
    report={}
    for key in ("symbol","side","regime","vwap","reason"):
        g=defaultdict(list)
        for t in trades:g[t[key]].append(t)
        report[key]={k:metric(v) for k,v in sorted(g.items())}
    return report

def two_r(data,ev,window,limit,cost):
    # One predeclared 50x diagnostic with 1% planned risk. Stop distance
    # 1.25 ATR; fixed net 2R at base costs, 3h maximum holding.
    # Limit order set from last closed signal price, expires after 4 bars.
    # No target credited on fill bar. If stop and liquidation both touched,
    # conservative liquidation proxy. No queue or mark-price data.
    a,b=window;balance=peak=CAPITAL;dd=0.;skip=a;cool={};daily={}
    trades=[];unfilled=liq_count=reject=tp_count=0
    lev=50;liq=.015
    for i,s,d,atr in sorted((i,s,d,atr) for s,items in ev.items() for i,d,atr in items if a<=i and i+16<=b):
        rows=data[s][0];day=rows[i][0]//86400
        if i<skip or i<cool.get(s,0) or balance<=0 or daily.get(day,0)<=-CAPITAL*.03:continue
        fill=i
        if limit:
            entry=rows[i-1][4]-d*.25*atr
            fill=None
            for j in range(i,i+4):
                _,o,h,l,c,v=rows[j]
                if (d==1 and l<entry) or (d==-1 and h>entry):
                    fill=j;break
            if fill is None:
                unfilled+=1;skip=i+4;continue
        else:entry=rows[i][1]
        dist=1.25*atr/entry
        if not .0005<=dist<liq-.001:
            reject+=1;skip=fill+1;continue
        risk=dist+cost;target=2*(dist+COST)+COST
        sl=entry*(1-d*dist);tp=entry*(1+d*target);lp=entry*(1-d*liq)
        day=rows[fill][0]//86400
        remaining=max(0.,CAPITAL*.03+daily.get(day,0))
        notional=min(balance*.01/risk,remaining/risk,min(balance,CAPITAL)/(1/lev+cost))
        if notional<=0:skip=fill+1;continue
        last=fill+11;price=rows[last][4];reason="TIME";ret=None
        for j in range(fill,last+1):
            _,o,h,l,c,v=rows[j]
            if (d==1 and l<=lp) or (d==-1 and h>=lp):
                ret=-1/lev-cost;reason="LIQ_PROXY";last=j;break
            if (d==1 and l<=sl) or (d==-1 and h>=sl):
                price=min(o,sl) if d==1 else max(o,sl);reason="SL";last=j;break
            if (not limit or j>fill) and ((d==1 and h>=tp) or (d==-1 and l<=tp)):
                price=tp;reason="TP";last=j;break
        if ret is None:ret=d*(price-entry)/entry-cost
        net=notional*ret;balance+=net;peak=max(peak,balance);dd=max(dd,(peak-balance)/peak)
        trades.append(dict(net=net));liq_count+=reason=="LIQ_PROXY";tp_count+=reason=="TP"
        skip=last+1;day=rows[last][0]//86400;daily[day]=daily.get(day,0)+net
        if reason in ("SL","LIQ_PROXY"):cool[s]=last+5
    return dict(**metric(trades),dd=round(dd*100,2),unfilled=unfilled,rejected=reject,liq_proxy=liq_count,tp=tp_count)

def main():
    data={};cs={}
    for s in ASSETS:
        rows=get_prices(s);fs=features(rows);data[s]=(rows,fs)
        h1=higher(rows,3600);h4=higher(rows,14400)
        ctx=context(rows,get_metrics(s),get_funding(s))
        coverage=[round(100*sum(c is not None for c in ctx[a:b])/(b-a),2) for a,b in (TRAIN,VALID,TEST)]
        print("AUDIT_COVERAGE",s,coverage,flush=True)
        if min(coverage)<85:raise RuntimeError("Insufficient derivatives coverage")
        cs[s]=[(i+1,d,f[3],x) for i,f in enumerate(fs[:-1])
               for d in (1,-1) if (x:=vector(f,h1[i],h4[i],ctx[i],d,s)) is not None]
    def labeled(window):
        a,b=window
        return [(x,y) for s,items in cs.items() for i,d,atr,x in items
                if a<=i and i+HOLD<=b and
                (y:=outcome(data[s][0],i,d,atr,SL,1.,HOLD)) is not None]
    fit=labeled((TRAIN[0],FIT_END));caldata=labeled(CAL)
    if (len(fit),len(caldata))!=(11694,3780):raise RuntimeError("Original sample mismatch")
    model=Model().fit(fit,REG);ca,cb=calibrate(model,caldata)
    def events(window):
        a,b=window;ev={}
        for s,items in cs.items():
            best={}
            for i,d,atr,x in items:
                if not a<=i or i+HOLD>b:continue
                p=logistic(ca*model.score(x)+cb)
                if p>=THRESHOLD and (i not in best or p>best[i][0]):best[i]=(p,d,atr)
            ev[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
        return ev
    ev=events(VALID)
    ref=simulate(data,ev,tuple(ASSETS),VALID,SL,1.,HOLD,cost=COST)
    if any(ref[k]!=v for k,v in EXPECTED.items()):raise RuntimeError(f"Original replay mismatch: {ref}")
    tr=original_trace(data,ev,VALID,COST)
    if any(metric(tr)[k]!=ref[k] for k in ("n","wins","win","net","pf")):raise RuntimeError("Trace mismatch")
    diagnostics={name:dict(base=two_r(data,ev,VALID,lim,COST),stress=two_r(data,ev,VALID,lim,STRESS))
                 for name,lim in (("market",False),("limit",True))}
    print("REFERENCE13",json.dumps(ref),flush=True)
    print("SELECTION_DIAGNOSTICS13",json.dumps(dict(groups=groups(tr),net_2R=diagnostics)),flush=True)
    # Once this result is published, this period is no longer an untouched holdout.
    # Original configuration only, not the 2R/limit variants.
    tev=events(TEST)
    te=simulate(data,tev,tuple(ASSETS),TEST,SL,1.,HOLD,cost=COST)
    stress=simulate(data,tev,tuple(ASSETS),TEST,SL,1.,HOLD,cost=STRESS)
    trows=data[ASSETS[0]][0]
    passed=te["n"]>=40 and te["win"]>=70 and te["net"]>0 and te["pf"]>=1.5 and te["dd"]<=10 and stress["net"]>0 and stress["pf"]>=1
    report=dict(reference=ref,selection_groups=groups(tr),selection_2R=diagnostics,
                original_config=dict(threshold=THRESHOLD,reg=REG,sl_atr=SL,gross_rr=1.,hold=HOLD,notional_cap=1.5),
                test_start=utc(trows[TEST[0]][0]),test_end_exclusive=utc(trows[TEST[1]-1][0]+STEP),
                reserved_test=te,stress=stress,passed=passed,
                holdout_status="CONSUMED: do not tune against this period",
                limitation="Original gross 1:1, up to 4h, 1.5x notional cap; not the requested high-leverage 2R model. 2R diagnostics on old selection only; 15m OHLC and approximate liquidation.")
    print("REPORT13",json.dumps(report),flush=True)
    with open("intraday_frozen_audit.json","w") as f:json.dump(report,f,indent=2)
    print("DECISION ORIGINAL_TEST_PASS_ONLY" if passed else "DECISION ORIGINAL_TEST_FAIL",flush=True)

if __name__=="__main__":main()
