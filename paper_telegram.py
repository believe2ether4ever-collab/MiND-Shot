"""Telegram transport for experimental paper bots; never logs secrets."""
import json
import os
import subprocess
import time

def notify(text, kind="event", **fields):
    token=os.getenv("TG_TOKEN","").strip()
    chat=os.getenv("TG_CHAT_ID","").strip()
    if not token or not chat:
        print("PAPER_TELEGRAM_MISSING_CREDENTIALS",flush=True)
        return False
    url="https://api.telegram.org/bot"+token+"/sendMessage"
    payload=json.dumps({"chat_id":chat,"text":text})
    # Only retry immediately when the connection itself failed or Telegram
    # explicitly rate-limited the request. Ambiguous sends remain queued.
    for family in ("-4","-6","-4"):
        try:
            p=subprocess.run(["curl","--silent","--show-error",family,
                "--proto","=https","--connect-timeout","8","--max-time","20",
                "--request","POST","--header","Content-Type: application/json",
                "--data-binary","@-","--write-out","\n%{http_code}",url],
                input=payload,text=True,capture_output=True,timeout=25)
        except (OSError,subprocess.TimeoutExpired):
            print("PAPER_TELEGRAM_TRANSPORT_ERROR",flush=True)
            return False
        if p.returncode:
            print("PAPER_TELEGRAM_NETWORK",family,p.returncode,flush=True)
            if p.returncode in (5,6,7):
                time.sleep(2);continue
            return False
        try:
            body,status=p.stdout.rsplit("\n",1)
            r=json.loads(body);status=int(status)
        except (ValueError,TypeError):
            print("PAPER_TELEGRAM_INVALID_RESPONSE",flush=True);return False
        if 200<=status<300 and r.get("ok") is True:
            print("PAPER_TELEGRAM_ACCEPTED",int(r["result"]["message_id"]),flush=True)
            return True
        print("PAPER_TELEGRAM_HTTP",status,flush=True)
        if status==429:
            delay=max(1,int(r.get("parameters",{}).get("retry_after",2)))
            if delay<=10:
                time.sleep(delay);continue
        return False
    return False
