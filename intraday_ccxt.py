"""Read-only CCXT market adapter. No API credentials, no order operations."""
import time
import math
import ccxt

def closed_candles(exchange,symbol,timeframe,limit=200,now=None):
    now=int(time.time()*1000) if now is None else now
    step=exchange.parse_timeframe(timeframe)*1000
    rows=exchange.fetch_ohlcv(symbol,timeframe=timeframe,limit=limit)
    rows=sorted({int(r[0]):r for r in rows if int(r[0])+step<=now}.values())
    if len(rows)<100 or any(b[0]-a[0]!=step for a,b in zip(rows,rows[1:])):
        raise RuntimeError("Insufficient continuous closed CCXT candles")
    if any(not all(math.isfinite(float(x)) for x in r) or min(r[1:5])<=0 or r[5]<0 for r in rows):
        raise RuntimeError("Invalid CCXT candles")
    if now-rows[-1][0]-step>2*step:
        raise RuntimeError("Stale CCXT candles")
    return [(int(r[0])//1000,*map(float,r[1:6])) for r in rows]

def main():
    exchange=ccxt.bitget({"enableRateLimit":True,"timeout":20000,"options":{"defaultType":"swap"}})
    exchange.load_markets()
    for symbol in ("BTC/USDT:USDT","ETH/USDT:USDT"):
        market=exchange.market(symbol)
        if not market.get("swap") or not market.get("linear"):
            raise RuntimeError("Expected linear perpetual market")
        for tf in ("5m","15m","1h","4h"):
            rows=closed_candles(exchange,symbol,tf)
            print("CCXT_CLOSED_OK",symbol,tf,len(rows),rows[-1][0],flush=True)

if __name__=="__main__":main()
