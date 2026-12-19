"""Predeclared 15m research sweep. No orders, alerts, or production state writes."""
from datetime import datetime, timezone
from itertools import product
import json
import math
from validate_15m import history, WARMUP
from mind_shot_15m import ASSETS, CAPITAL, STEP, indicators

# Fixed unseen window ending before the first baseline's Nov 10 start.
END=int(datetime(2026,11,10,tzinfo=timezone.utc).timestamp())
DAYS=90
N=96
TRAIN=(WARMUP,WARMUP+45*N)
VALID=(TRAIN[1],TRAIN[1]+20*N)
TEST=(VALID[1],WARMUP+DAYS*N)
COST=.0015
FAMILIES=("vwap_reversal","rsi_reversal","trend_pullback","liquidity_sweep","breakout")
MIN_TRAIN=60
MIN_VALID=30
MIN_TEST=40

def features(rows):
    s,e50,e200=indicators(rows)
    out=[]
    for i,c in enumerate(rows):
        if i<220:
            out.append(None); continue
        a,z,r,atr,vwap,r14=(s[k][i] for k in ("adx","vwap_z","rsi2","atr","vwap","rsi14"))
        zp,rp,r14p=(s[k][i-1] for k in ("vwap_z","rsi2","rsi14"))
        vals=(a,z,r,atr,vwap,r14,zp,rp,r14p,e50[i],e200[i])
        if any(v is None or not math.isfinite(v) for v in vals) or atr<=0:
            out.append(None); continue
        o,h,l,p,v=c[1:]
        old=rows[i-20:i]
        av=sum(x[5] for x in old)/20
        if av<=0:
            out.append(None); continue
        hi=max(x[2] for x in old); lo=min(x[3] for x in old)
        out.append((a,z,r,atr,vwap,r14,zp,rp,r14p,e50[i],e200[i],o,h,l,p,v/av,hi,lo,rows[i-1][4]))
    return out

def signal(f, family, strict, minvol):
    if f is None: return 0
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,vol,hi,lo,prev=f
    if vol<minvol: return 0
    if family=="vwap_reversal":
        threshold=(1.5,2.,2.5)[strict]
        if a>=25: return 0
        long=zp<=-threshold and z>zp and p>o
        short=zp>=threshold and z<zp and p<o
    elif family=="rsi_reversal":
        threshold=(20,10,5)[strict]
        if a>=25: return 0
        long=rp<=threshold and r>rp and p>o
        short=rp>=100-threshold and r<rp and p<o
    elif family=="trend_pullback":
        threshold=(50,45,40)[strict]
        if a<18: return 0
        long=e50>e200 and p>e200 and r14p<threshold and r14>r14p and p>o
        short=e50<e200 and p<e200 and r14p>100-threshold and r14<r14p and p<o
    elif family=="liquidity_sweep":
        depth=(0.,.15,.3)[strict]*atr
        long=l<lo-depth and p>lo and p>o
        short=h>hi+depth and p<hi and p<o
    else:
        depth=(0.,.15,.3)[strict]*atr
        if a<18: return 0
        long=p>hi+depth and p>e50>e200
        short=p<lo-depth and p<e50<e200
    return 1 if long and not short else -1 if short and not long else 0

def events(data, family, strict, minvol):
    return {s:[(i+1,side,f[3]) for i,f in enumerate(fs[:-1])
               if (side:=signal(f,family,strict,minvol))]
            for s,(_,fs) in data.items()}

def simulate(data, ev, scope, window, sl_atr, rr, hold, cost=COST):
    start,end=window
    # Position enters next open. One global position; deterministic BTC priority.
    candidates=sorted((i,s,d,atr) for s in scope for i,d,atr in ev[s] if start<=i<end)
    balance=peak=CAPITAL; dd=0.; trades=[]; skip=start; cooldown={}; daily={}
    for i,s,d,atr in candidates:
        if i<skip or i<cooldown.get(s,0) or daily.get(data[s][0][i][0]//86400,0)<=-CAPITAL*.03:
            continue
        rows=data[s][0]
        entry=rows[i][1]
        dist=sl_atr*atr
        if not .001<=dist/entry<=.05 or balance<=0: continue
        # Reject tiny gross targets eaten by friction, not a free win-rate hack.
        if rr*dist/entry<=cost*1.25: continue
        notional=min(balance*.01/(dist/entry+cost),balance*1.5)
        sl=entry-d*dist; tp=entry+d*dist*rr
        last=min(i+hold-1,end-1); reason="TIME"; price=rows[last][4]
        for j in range(i,last+1):
            _,o,h,l,c,_=rows[j]
            if (d==1 and l<=sl) or (d==-1 and h>=sl):
                reason="SL"; price=min(o,sl) if d==1 else max(o,sl); last=j; break
            if (d==1 and h>=tp) or (d==-1 and l<=tp):
                reason="TP"; price=tp; last=j; break
        net=notional*(d*(price-entry)/entry-cost)
        balance+=net; peak=max(peak,balance); dd=max(dd,(peak-balance)/peak)
        trades.append(net); skip=last+1
        day=rows[last][0]//86400; daily[day]=daily.get(day,0)+net
        if reason=="SL": cooldown[s]=last+5
    n=len(trades); w=sum(x>0 for x in trades); gp=sum(x for x in trades if x>0); gl=-sum(x for x in trades if x<0)
    # Wilson lower bound: sample-size context, not a guarantee under serial dependence.
    p=w/n if n else 0
    low=(p+1.96**2/(2*n)-1.96*math.sqrt(p*(1-p)/n+1.96**2/(4*n*n)))/(1+1.96**2/n) if n else 0
    return dict(n=n,wins=w,win=round(p*100,2),wilson_low=round(low*100,2),net=round(balance-CAPITAL,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0),dd=round(dd*100,2))

def qualifies(m,n,win=70):
    return m["n"]>=n and m["win"]>=win and m["net"]>0 and m["pf"]>=1.2 and m["dd"]<=15

def main():
    data={}
    for s in ASSETS:
        rows=history(s,END,DAYS*N+WARMUP)
        data[s]=(rows,features(rows))
        print(s,len(rows),"verified bars",flush=True)
    scopes=[(s,) for s in ASSETS]+[tuple(ASSETS)]
    ranked=[]; count=0; train_pass=0
    for family,strict,vol in product(FAMILIES,range(3),(.8,1.2)):
        ev=events(data,family,strict,vol)
        for sl,rr,hold,scope in product((1.5,2.5,3.5),(.5,.75,1.,1.5),(8,16),scopes):
            count+=1
            tr=simulate(data,ev,scope,TRAIN,sl,rr,hold)
            if not qualifies(tr,MIN_TRAIN,60): continue
            train_pass+=1
            va=simulate(data,ev,scope,VALID,sl,rr,hold)
            cfg=dict(family=family,strict=strict,volume=vol,sl_atr=sl,rr=rr,hold=hold,scope=scope)
            ranked.append((cfg,tr,va))
    print("SWEEP",json.dumps(dict(configurations=count,train_pass=train_pass,validation_candidates=len(ranked))),flush=True)
    # No test-driven retries. Rank on validation only, once.
    viable=[x for x in ranked if qualifies(x[2],MIN_VALID)]
    ranked.sort(key=lambda x:(qualifies(x[2],MIN_VALID),x[2]["net"]>0,x[2]["n"]>=MIN_VALID,x[2]["win"],x[2]["net"]),reverse=True)
    print("TOP_VALIDATION",json.dumps([dict(config=c,train=t,validation=v) for c,t,v in ranked[:5]]),flush=True)
    if not viable:
        print("DECISION NO_PASS: no candidate meets validation criteria; holdout not inspected.",flush=True)
        return
    c,tr,va=max(viable,key=lambda x:(x[2]["net"],x[2]["wilson_low"]))
    ev=events(data,c["family"],c["strict"],c["volume"])
    args=(data,ev,c["scope"],TEST,c["sl_atr"],c["rr"],c["hold"])
    te=simulate(*args)
    stress=simulate(*args,cost=.0025)
    passed=qualifies(te,MIN_TEST) and stress["net"]>0 and stress["pf"]>=1.0
    print("LOCKED_RESULT",json.dumps(dict(config=c,train=tr,validation=va,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
