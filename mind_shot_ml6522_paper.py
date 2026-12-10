"""Frozen round-4 candidate. Public market data and paper positions only.
No exchange API keys, order endpoints, or production state.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen

from mind_shot_15m import ASSETS,STEP,CAPITAL,contiguous
from optimize_15m import TRAIN,VALID,features,simulate
from optimize_futures_15m import get_prices,get_metrics,get_funding,context,COST
from optimize_mtf_15m import higher
from optimize_ml_15m import Model,calibrate,logistic,vector,outcome,FIT_END,CAL

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"state"/"ml6522_frozen.json"
STATE=ROOT/"state"/"ml6522_paper.json"
REG=.02
THRESHOLD=.55
SL_ATR=2.5
RR=1.
HOLD=16
EXPECTED=dict(n=46,wins=30,win=65.22,net=19.33,pf=1.157,dd=3.09)
BASE="https://fapi.binance.com"

def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def train():
    data={};cs={}
    for s in ASSETS:
        print("Loading fixed archive",s,flush=True)
        rows=get_prices(s);fs=features(rows)
        data[s]=(rows,fs)
        h1=higher(rows,3600);h4=higher(rows,14400)
        ctx=context(rows,get_metrics(s),get_funding(s))
        cs[s]=[(i+1,d,f[3],x) for i,f in enumerate(fs[:-1])
               for d in (1,-1) if i+1<VALID[1] and (x:=vector(f,h1[i],h4[i],ctx[i],d,s)) is not None]
    def labeled(window):
        start,end=window
        return [(x,y) for s,items in cs.items() for i,d,atr,x in items
                if start<=i and i+HOLD<=end and
                (y:=outcome(data[s][0],i,d,atr,SL_ATR,RR,HOLD)) is not None]
    fit=labeled((TRAIN[0],FIT_END));caldata=labeled(CAL)
    if (len(fit),len(caldata))!=(11694,3780):
        raise RuntimeError(f"Original training sample mismatch: {len(fit)}, {len(caldata)}")
    m=Model().fit(fit,REG);a,b=calibrate(m,caldata)
    ev={}
    for s,items in cs.items():
        best={}
        for i,d,atr,x in items:
            if not VALID[0]<=i or i+HOLD>VALID[1]:continue
            p=logistic(a*m.score(x)+b)
            if p>=THRESHOLD and (i not in best or p>best[i][0]):best[i]=(p,d,atr)
        ev[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
    metrics=simulate(data,ev,tuple(ASSETS),VALID,SL_ATR,RR,HOLD,cost=COST)
    print("REPRODUCTION",json.dumps(metrics),flush=True)
    if any(metrics[k]!=v for k,v in EXPECTED.items()):
        raise RuntimeError("Round-4 reference not reproduced; model not saved")
    put(MODEL,dict(version="round4-6522",model=vars(m),cal=[a,b],reference=metrics))
    print("Frozen model saved. Selection result only, not independent validation.",flush=True)
    return m,(a,b)

def load_model():
    if not MODEL.exists():return train()
    x=json.loads(MODEL.read_text(encoding="utf-8"))
    if x.get("version")!="round4-6522" or any(x["reference"].get(k)!=v for k,v in EXPECTED.items()):
        raise RuntimeError("Unexpected model file; use --train to rebuild")
    m=Model()
    for k in ("mean","sd","w","b"):setattr(m,k,x["model"][k])
    return m,tuple(x["cal"])

def api(path,**params):
    url=BASE+path+"?"+urlencode(params)
    with urlopen(Request(url,headers={"User-Agent":"MiND-Shot-paper/1.0"}),timeout=15) as r:
        out=json.load(r)
    if not isinstance(out,list):raise RuntimeError("Unexpected public market response")
    return out

def klines(s,interval,limit,now):
    step={"15m":900,"1m":60}[interval]
    rows=api("/fapi/v1/klines",symbol=s,interval=interval,limit=limit)
    out=sorted({int(r[0])//1000:(int(r[0])//1000,*map(float,r[1:6])) for r in rows}.values())
    out=[c for c in out if c[0]+step<=now]
    if not out or not contiguous(out,step) or not all(all(math.isfinite(x) for x in c) and min(c[1:5])>0 and c[5]>=0 for c in out):
        raise RuntimeError("Missing or invalid closed candles")
    return out

def live_context(s,t):
    # Identical 5m timestamp join and 10-minute lag used in research.
    def series(endpoint,field):
        rows=api("/futures/data/"+endpoint,symbol=s,period="5m",limit=40)
        return {int(r["timestamp"])//1000:float(r[field]) for r in rows}
    oi=series("openInterestHist","sumOpenInterest")
    ratio=series("globalLongShortAccountRatio","longShortRatio")
    taker=series("takerlongshortRatio","buySellRatio")
    f=api("/fapi/v1/fundingRate",symbol=s,endTime=t*1000,limit=5)
    rates=sorted((int(r["fundingTime"])//1000,float(r["fundingRate"])) for r in f if int(r["fundingTime"])//1000<=t)
    if not rates or t-rates[-1][0]>86400:raise RuntimeError("Funding stale")
    vals=(oi[t],oi[t-900],oi[t-3600],ratio[t],taker[t])
    if not all(math.isfinite(v) and v>0 for v in vals) or not math.isfinite(rates[-1][1]):
        raise RuntimeError("Invalid derivatives data")
    return (vals[0]/vals[1]-1,vals[0]/vals[2]-1,vals[3],vals[4],rates[-1][1])

def emit(msg):
    print(msg,flush=True)
    # Optional separate credentials, only with explicit --telegram flag.
    if not SEND:return
    token=os.environ.get("PAPER_TG_TOKEN","").strip()
    chat=os.environ.get("PAPER_TG_CHAT_ID","").strip()
    if not token or not chat:return
    try:
        req=Request("https://api.telegram.org/bot"+token+"/sendMessage",
            data=json.dumps(dict(chat_id=chat,text=msg)).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=12) as r:
            if not json.load(r).get("ok"):print("Telegram delivery failed",flush=True)
    except Exception:print("Telegram delivery failed; check credentials privately",flush=True)

def stats(st):
    n=len(st["trades"]);w=sum(t["net"]>0 for t in st["trades"])
    return f"Paper: {w}/{n} wins ({100*w/n:.2f}%)" if n else "Paper: no completed trades"

def update(st,now):
    t=st.get("position")
    if not t:return
    rows=klines(t["symbol"],"1m",1500,now)
    pending=[r for r in rows if r[0]>=t["next"]]
    if not pending:return
    if pending[0][0]!=t["next"]:raise RuntimeError("Paper position frozen: missing minute bars")
    for ts,o,h,l,c,v in pending:
        if t.get("entry") is None:
            entry=o;dist=SL_ATR*t["atr"]
            if not .001<=dist/entry<=.05 or RR*dist/entry<=COST*1.25:
                st["position"]=None;put(STATE,st);emit("PAPER: entry cancelled, distance outside model limits");return
            d=t["side"]
            notional=min(st["balance"]*.01/(dist/entry+COST),st["balance"]*1.5)
            t.update(entry=entry,sl=entry-d*dist,tp=entry+d*dist*RR,notional=notional,started=ts)
            put(STATE,st)
            emit(f"PAPER FILLED | {t['symbol']} | {'LONG' if d==1 else 'SHORT'}\nEntry {entry:.2f} | TP {t['tp']:.2f} | SL {t['sl']:.2f}\nEstimated risk {notional*(dist/entry+COST):.2f} EUR-equivalent")
        d=t["side"];reason=None;price=c
        if (d==1 and l<=t["sl"]) or (d==-1 and h>=t["sl"]):
            reason="SL";price=min(o,t["sl"]) if d==1 else max(o,t["sl"])
        elif (d==1 and h>=t["tp"]) or (d==-1 and l<=t["tp"]):
            reason="TP";price=t["tp"]
        elif ts+60>=t["started"]+HOLD*STEP:
            reason="TIME"
        t["next"]=ts+60
        if reason:
            net=t["notional"]*(d*(price-t["entry"])/t["entry"]-COST)
            st["balance"]+=net
            st["trades"].append(dict(**t,closed=ts+60,exit=price,reason=reason,net=net))
            st["position"]=None;put(STATE,st)
            emit(f"PAPER EXIT | {t['symbol']} | {reason}\nNet {net:+.2f} EUR-equivalent | Balance {st['balance']:.2f}\n{stats(st)}")
            return
        put(STATE,st)

def poll(model,cal):
    st=json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else dict(balance=CAPITAL,position=None,seen={},trades=[])
    now=int(time.time())
    if st["position"]:
        update(st,now);return
    if st["balance"]<=0 or sum(t["net"] for t in st["trades"] if t["closed"]//86400==now//86400)<=-CAPITAL*.03:return
    for s in ASSETS:
        if any(t["symbol"]==s and t["reason"]=="SL" and now-t["closed"]<3600 for t in st["trades"]):continue
        try:
            rows=klines(s,"15m",1500,now)
            if len(rows)<1000 or now-(rows[-1][0]+STEP)>180:continue
            ts=rows[-1][0]
            if st["seen"].get(s)==ts:continue
            f=features(rows)[-1];h1=higher(rows,3600)[-1];h4=higher(rows,14400)[-1]
            ctx=live_context(s,ts+STEP-600)
            scores=[]
            for d in (1,-1):
                x=vector(f,h1,h4,ctx,d,s)
                if x is not None:scores.append((logistic(cal[0]*model.score(x)+cal[1]),d))
            st["seen"][s]=ts;put(STATE,st)
            if not scores:continue
            score,d=max(scores,key=lambda p:p[0])
            print(f"{s}: model score {score:.1%} | {'LONG' if d==1 else 'SHORT'}",flush=True)
            if score<THRESHOLD:continue
            ref=rows[-1][4];dist=SL_ATR*f[3]
            if not .001<=dist/ref<=.05 or dist/ref<=COST*1.25:continue
            # Future minute-open paper fill, never retroactive next-15m open.
            start=(int(time.time())//60+1)*60
            st["position"]=dict(symbol=s,side=d,atr=f[3],score=score,entry=None,next=start)
            put(STATE,st)
            emit(f"MiND-Shot ML | PAPER TRADE IDEA | {s} {'LONG' if d==1 else 'SHORT'}\nReference {ref:.2f} | Indicative TP {ref+d*dist:.2f} | SL {ref-d*dist:.2f}\nPaper entry next full minute; levels then fixed.\nModel score {score:.1%} (not guaranteed probability).\nHistorical selection 65.22%, 30/46; NOT independently validated.\n{stats(st)}")
            return
        except Exception as e:
            print(f"{s}: no signal; data/model error {type(e).__name__}: {e}",flush=True)

SEND=False
def main():
    global SEND
    p=argparse.ArgumentParser()
    p.add_argument("--train",action="store_true")
    p.add_argument("--once",action="store_true")
    p.add_argument("--telegram",action="store_true")
    args=p.parse_args();SEND=args.telegram
    if args.train:train();return
    model,cal=load_model()
    print("MiND-Shot ML6522 PAPER | no exchange orders | Ctrl+C stops",flush=True)
    while True:
        try:poll(model,cal)
        except Exception as e:print("Paper poll stopped safely:",type(e).__name__,str(e),flush=True)
        if args.once:return
        time.sleep(20)

if __name__=="__main__":
    main()
