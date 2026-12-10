"""Cloud-only paper adaptation to Bitget. No exchange orders.
Binance selection result does not transfer to Bitget; collect forward results.
"""
import argparse
import json
import math
import time
from pathlib import Path
import mind_shot_ml6522_paper as bot
from mind_shot_15m import api,ASSETS,STEP,CAPITAL,contiguous,notify
from optimize_15m import features
from optimize_mtf_15m import higher
from optimize_ml_15m import vector,logistic

ROOT=Path(__file__).resolve().parent
STATE=ROOT/"state"/"ml6522_bitget_cloud.json"
MODEL=ROOT/"state"/"ml6522_frozen.json"
OUTBOX=ROOT/"state"/"ml6522_bitget_outbox.json"
COST=bot.COST
THRESHOLD=bot.THRESHOLD
SL_ATR=bot.SL_ATR
HOLD=bot.HOLD
RR=bot.RR
put=bot.put

def klines(s,interval,limit,now):
    step={"15m":900,"1m":60}[interval]
    params=dict(category="USDT-FUTURES",symbol=s,interval=interval)
    raw=api("candles",**params,limit=1000)
    if interval=="15m":
        first=min(int(r[0]) for r in raw)
        raw+=api("history-candles",**params,limit=200,endTime=first-1)
    rows=sorted({int(r[0])//1000:(int(r[0])//1000,*map(float,r[1:6])) for r in raw}.values())
    rows=[r for r in rows if r[0]+step<=now]
    if not rows or not contiguous(rows,step) or not all(all(math.isfinite(x) for x in r) and min(r[1:5])>0 and r[5]>=0 for r in rows):
        raise RuntimeError("Missing or invalid closed Bitget bars")
    return rows

def live_context(s,t):
    # Use the same feature definitions and conservative lag, but Bitget
    # supplies exchange-specific OI, account ratio, volume and funding.
    oi={int(r["timestamp"])//1000:float(r["openInterest"]) for r in api("open-interest-history",symbol=s,period="5m")["list"]}
    ratio={int(r["ts"])//1000:float(r["longShortRatio"]) for r in api("futures-long-short",symbol=s,period="5m")}
    taker={int(r["ts"])//1000:float(r["buyVolume"])/float(r["sellVolume"]) for r in api("futures-active-buy-sell",symbol=s,period="5m") if float(r["sellVolume"])>0}
    funding=api("history-fund-rate",category="USDT-FUTURES",symbol=s,limit=10)["resultList"]
    rates=sorted((int(r["fundingRateTimestamp"])//1000,float(r["fundingRate"])) for r in funding if int(r["fundingRateTimestamp"])//1000<=t)
    if not rates or t-rates[-1][0]>86400:raise RuntimeError("Funding stale")
    vals=(oi[t],oi[t-900],oi[t-3600],ratio[t],taker[t])
    if not all(math.isfinite(v) and v>0 for v in vals) or not math.isfinite(rates[-1][1]):raise RuntimeError("Invalid derivatives data")
    return vals[0]/vals[1]-1,vals[0]/vals[2]-1,vals[3],vals[4],rates[-1][1]

def emit(msg):
    msg="MiND-Shot | BITGET CLOUD PAPER (experimentell)\n"+msg.replace("Historical selection 65.22%, 30/46; NOT independently validated.","Binance historical selection 65.22%; Bitget performance NOT validated.")
    queue=json.loads(OUTBOX.read_text()) if OUTBOX.exists() else []
    queue.append(msg)
    put(OUTBOX,queue)
    print(msg,flush=True)

bot.STATE=STATE
bot.MODEL=MODEL
bot.klines=klines
bot.live_context=live_context
bot.emit=emit
update=bot.update
stats=bot.stats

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
            if len(rows)<1000 or now-(rows[-1][0]+STEP)>720:continue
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
            emit(f"PAPER TRADE IDEA | {s} {'LONG' if d==1 else 'SHORT'}\nReference {ref:.2f} | Indicative TP {ref+d*dist:.2f} | SL {ref-d*dist:.2f}\nPaper entry next full minute; levels then fixed.\nModel score {score:.1%} (not guaranteed probability).\nHistorical selection 65.22%, 30/46; NOT independently validated.\n{stats(st)}")
            return
        except Exception as e:
            print(f"{s}: no signal; data/model error {type(e).__name__}: {e}",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--deliver",action="store_true")
    args=p.parse_args()
    if args.deliver:
        if not OUTBOX.exists():return
        queue=json.loads(OUTBOX.read_text())
        while queue:
            if not notify(queue[0],"event",strategy="ml6522_bitget_cloud"):
                raise RuntimeError("Paper message delivery failed; retained for retry")
            queue.pop(0)
            put(OUTBOX,queue)
        return
    m,cal=bot.load_model()
    if args.check:
        now=int(time.time())
        for s in ASSETS:
            rows=klines(s,"15m",1000,now)
            if len(rows)<1000:raise RuntimeError("Insufficient warmup")
            f=features(rows)[-1];h1=higher(rows,3600)[-1];h4=higher(rows,14400)[-1]
            ctx=live_context(s,rows[-1][0]+STEP-600)
            x=vector(f,h1,h4,ctx,1,s)
            if x is None:raise RuntimeError("Feature mismatch")
            print("CLOUD_FEATURES_OK",s,len(rows),len(x),round(logistic(cal[0]*m.score(x)+cal[1]),4),flush=True)
        return
    poll(m,cal)

if __name__=="__main__":main()
