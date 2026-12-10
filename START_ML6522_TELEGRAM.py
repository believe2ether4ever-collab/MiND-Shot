"""Local Telegram launcher. Credentials remain in this process only."""
import getpass
import json
import os
import sys
from urllib.request import Request, urlopen
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

def main():
    token=os.environ.get("PAPER_TG_TOKEN") or getpass.getpass("Telegram Bot Token (hidden): ").strip()
    chat=os.environ.get("PAPER_TG_CHAT_ID") or getpass.getpass("Telegram Chat ID (hidden): ").strip()
    if not token or not chat:
        print("Token and chat ID are required.")
        return 1
    try:
        req=Request("https://api.telegram.org/bot"+token+"/sendMessage",
            data=json.dumps(dict(chat_id=chat,text="MiND-Shot ML 65.22 | 15M PAPER\nLokaler Telegram-Test. Keine echte Order.")).encode(),
            headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=15) as r:
            if not json.load(r).get("ok"):raise RuntimeError("Delivery rejected")
    except Exception:
        print("Telegram test failed. Check bot token/chat ID privately.")
        return 1
    print("Telegram delivery accepted. Starting paper bot.",flush=True)
    os.environ["PAPER_TG_TOKEN"]=token
    os.environ["PAPER_TG_CHAT_ID"]=chat
    import mind_shot_ml6522_paper as bot
    sys.argv=[sys.argv[0],"--telegram"]
    bot.main()
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nPaper bot stopped.")
