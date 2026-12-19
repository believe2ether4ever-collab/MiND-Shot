"""Research round 2: exchange-native futures archives, no trading or alerts."""
from __future__ import annotations
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from itertools import product
import csv
import io
import json
import math
import time
from urllib.request import urlopen, Request
from zipfile import ZipFile

from optimize_15m import END,DAYS,N,WARMUP,TRAIN,VALID,TEST,features,signal,simulate,qualifies
from mind_shot_15m import ASSETS,STEP

ROOT="https://data.binance.vision/data/futures/um/"
# Extra funding reserve in addition to estimated round-trip friction.
COST=.0017
STRESS=.0027
BEGIN=END-(DAYS*N+WARMUP)*STEP

def dt(t):
    return datetime.fromtimestamp(t,timezone.utc)

def stamp(s):
    try:
        n=int(s)
        return n//1000000 if n>10**14 else n//1000 if n>10**11 else n
    except ValueError:
        return int(datetime.fromisoformat(s.replace("Z","+00:00")).replace(tzinfo=timezone.utc).timestamp())

def archive(path):
    for attempt in range(3):
        try:
            with urlopen(Request(ROOT+path,headers={"User-Agent":"MiND-Shot research"}),timeout=25) as r:
                body=r.read()
            with ZipFile(io.BytesIO(body)) as z:
                file=next(n for n in z.namelist() if n.endswith(".csv"))
                return list(csv.reader(io.StringIO(z.read(file).decode("utf-8-sig"))))
        except Exception as e:
            if attempt==2:
                raise RuntimeError(f"Archive unavailable: {path} ({type(e).__name__})") from e
            time.sleep(2**attempt)

def month_keys():
    t=dt(BEGIN-86400).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
    while t.timestamp()<END:
        yield t.strftime("%Y-%m")
        t=(t+timedelta(days=32)).replace(day=1)

def day_keys():
    t=dt(BEGIN-86400).replace(hour=0,minute=0,second=0,microsecond=0)
    while t.timestamp()<END:
        yield t.strftime("%Y-%m-%d")
        t+=timedelta(days=1)

def get_prices(s):
    result={}
    for m in month_keys():
        for r in archive(f"monthly/klines/{s}/15m/{s}-15m-{m}.zip"):
            try:
                c=(stamp(r[0]),*map(float,r[1:6]))
            except (ValueError,IndexError):
                continue
            if BEGIN<=c[0]<END and all(math.isfinite(x) for x in c) and min(c[1:5])>0 and c[5]>=0:
                result[c[0]]=c
    missing=[t for t in range(BEGIN,END,STEP) if t not in result]
    if missing:
        raise RuntimeError(f"{s}: {len(missing)} missing price bars")
    return [result[t] for t in range(BEGIN,END,STEP)]

def get_metrics(s):
    def one(day):
        path=f"daily/metrics/{s}/{s}-metrics-{day}.zip"
        try:
            rows=archive(path)
        except RuntimeError as e:
            print("MISSING_METRIC_FILE",str(e),flush=True)
            return {}
        out={}
        for r in csv.DictReader(io.StringIO("\n".join(",".join(r) for r in rows))):
            try:
                t=stamp(r["create_time"])
                a=float(r["sum_open_interest"])
                b=float(r["count_long_short_ratio"])
                c=float(r["sum_taker_long_short_vol_ratio"])
                if all(math.isfinite(x) and x>0 for x in (a,b,c)):
                    out[t]=(a,b,c)
            except (KeyError,ValueError,TypeError):
                continue
        return out
    out={}; ambiguous=set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pool.map(one,day_keys()):
            for t,x in page.items():
                if t in out and out[t]!=x: ambiguous.add(t)
                out[t]=x
    for t in ambiguous: out.pop(t,None)
    return out

def get_funding(s):
    out={}
    for m in month_keys():
        rows=archive(f"monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip")
        for r in csv.DictReader(io.StringIO("\n".join(",".join(r) for r in rows))):
            try:
                t=stamp(r.get("calc_time") or r.get("fundingTime"))
                rate=float(r.get("last_funding_rate") or r.get("fundingRate"))
                if math.isfinite(rate): out[t]=rate
            except (KeyError,ValueError,TypeError):
                continue
    if not out:
        raise RuntimeError(s+" missing funding history")
    return out

def context(rows,metrics,funding):
    ft=sorted(funding)
    result=[]
    for c in rows:
        # Archive label may denote start rather than end of a 5m interval.
        # Lag 10 minutes from signal close for conservative point-in-time join.
        t=c[0]+STEP-600
        fidx=bisect_right(ft,t)-1
        x=metrics.get(t); y=metrics.get(t-STEP); z=metrics.get(t-4*STEP)
        if x is None or y is None or z is None or fidx<0 or t-ft[fidx]>86400:
            result.append(None); continue
        result.append((x[0]/y[0]-1,x[0]/z[0]-1,x[1],x[2],funding[ft[fidx]]))
    return result

def gate(d,ctx,mode,threshold):
    if not d or ctx is None: return False
    oi,oi1,ratio,taker,fund=ctx
    if mode=="crowd_fade":
        return (ratio<1/threshold if d==1 else ratio>threshold) and d*fund<=.0003
    if mode=="flow_confirm":
        return oi>0 and (taker>threshold if d==1 else taker<1/threshold) and d*fund<.0005
    if mode=="deleverage":
        return oi1<-.002*threshold and d*fund<=.0003
    if mode=="balanced":
        return d*fund<.0002 and (ratio<1.6*threshold if d==1 else ratio>1/(1.6*threshold))
    return False

def signal2(f,ctx,family,strict,vol,mode,threshold):
    if f is None or ctx is None: return 0
    if family in ("vwap_reversal","rsi_reversal","trend_pullback","liquidity_sweep","breakout"):
        d=signal(f,family,strict,vol)
    else:
        a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
        oi,oi1,ratio,taker,fund=ctx
        if v<vol: return 0
        # Crowded positioning plus reversal after price/OI divergence.
        k=(.001,.002,.004)[strict]
        long=oi<-k and p>o and zp<-.5 and z>zp and ratio<1.2
        short=oi<-k and p<o and zp>.5 and z<zp and ratio>1.0
        if family=="position_squeeze":
            d=1 if long and not short else -1 if short and not long else 0
        else:
            long=oi>k and p>o and p>e50 and taker>1.05 and r14>50
            short=oi>k and p<o and p<e50 and taker<.95 and r14<50
            d=1 if long and not short else -1 if short and not long else 0
    return d if gate(d,ctx,mode,threshold) else 0

def main():
    data={}; contexts={}
    for s in ASSETS:
        rows=get_prices(s)
        data[s]=(rows,features(rows))
        contexts[s]=context(rows,get_metrics(s),get_funding(s))
        cov=[round(100*sum(c is not None for c in contexts[s][a:b])/(b-a),2) for a,b in (TRAIN,VALID,TEST)]
        print("COVERAGE",s,len(rows),cov,flush=True)
        if min(cov)<85:
            raise RuntimeError("Insufficient derivatives coverage; no forward fill or fake results")
    ranked=[]; count=0; tp=0; closest=[]
    families=("vwap_reversal","rsi_reversal","trend_pullback","liquidity_sweep","breakout","position_squeeze","oi_momentum")
    scopes=[(s,) for s in ASSETS]+[tuple(ASSETS)]
    for family,strict,vol,mode,threshold in product(families,range(3),(.8,1.2),("crowd_fade","flow_confirm","deleverage","balanced"),(1.05,1.25)):
        ev={s:[(i+1,d,f[3]) for i,f in enumerate(fs[:-1])
               if (d:=signal2(f,contexts[s][i],family,strict,vol,mode,threshold))]
            for s,(_,fs) in data.items()}
        for sl,rr,hold,scope in product((1.5,2.5,3.5),(.5,.75,1.,1.5),(8,16),scopes):
            count+=1
            tr=simulate(data,ev,scope,TRAIN,sl,rr,hold,cost=COST)
            cfg=dict(family=family,strict=strict,volume=vol,mode=mode,threshold=threshold,sl_atr=sl,rr=rr,hold=hold,scope=scope)
            if tr["n"]>=60 and tr["net"]>0:
                closest.append((cfg,tr))
            if not qualifies(tr,60,60): continue
            tp+=1
            va=simulate(data,ev,scope,VALID,sl,rr,hold,cost=COST)
            ranked.append((cfg,tr,va))
    print("SWEEP2",json.dumps(dict(configurations=count,train_pass=tp,validation_candidates=len(ranked))),flush=True)
    closest.sort(key=lambda x:(x[1]["win"],x[1]["net"]),reverse=True)
    print("TRAIN_DIAGNOSTIC",json.dumps([dict(config=c,train=t) for c,t in closest[:3]]),flush=True)
    viable=[x for x in ranked if qualifies(x[2],30)]
    ranked.sort(key=lambda x:(qualifies(x[2],30),x[2]["net"]>0,x[2]["n"]>=30,x[2]["win"],x[2]["net"]),reverse=True)
    print("TOP_VALIDATION2",json.dumps([dict(config=c,train=t,validation=v) for c,t,v in ranked[:5]]),flush=True)
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,tr,va=max(viable,key=lambda x:(x[2]["net"],x[2]["wilson_low"]))
    ev={s:[(i+1,d,f[3]) for i,f in enumerate(fs[:-1])
           if (d:=signal2(f,contexts[s][i],c["family"],c["strict"],c["volume"],c["mode"],c["threshold"]))]
        for s,(_,fs) in data.items()}
    args=(data,ev,c["scope"],TEST,c["sl_atr"],c["rr"],c["hold"])
    te=simulate(*args,cost=COST);stress=simulate(*args,cost=STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.0
    print("LOCKED_RESULT2",json.dumps(dict(config=c,train=tr,validation=va,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
