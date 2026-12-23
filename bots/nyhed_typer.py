"""Runde 54: hvilke slags nyheder får en mønt til at stige først og falde bagefter? Henter hele offentlige nyhedskanaler på Telegram til den interne cache og skriver kun tid, mønter og slags (ikke teksten)."""
import os
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .korea_hent import telegram

SLAGS = {"etf": r"\bETF|\bETP\b|19b-4|S-1\b", "kasse": r"treasury|strategic reserve|reserve strategy|microstrategy", "tilbagekøb": r"buy ?back|repurchas|burn", "partner": r"partner|collaborat|integrat|teams? up|join", "notering": r"\blist(s|ed|ing)?\b|roadmap|will add support|spot trading|上新|상장|거래지원|마켓",
         "future": r"perp|futures", "hack": r"hack|exploit|attack|drain|stolen|compromis", "fjernes": r"delist|remov", "retssag": r"sue|lawsuit|charge|wells|SEC\b|doj", "opgradering": r"mainnet|upgrade|launch|v2\b|v3\b|hard ?fork", "penge": r"rais(e|es|ed)|funding round|invest|acqui|series [ab]", "robinhood": r"robinhood", "coinbase": r"coinbase",
         "binance": r"binance", "upbit": r"upbit", "bithumb": r"bithumb", "okx": r"okx|okex", "bybit": r"bybit", "trump": r"trump|white house|world liberty|WLFI", "hval": r"whale|deposit(s|ed)? .*(to|into)|transferred", "airdrop": r"airdrop", "frigivelse": r"unlock"}
UD = {"USD", "USDT", "USDC", "KRW", "BUSD", "EUR", "GBP", "NFT", "API", "UTC", "AI", "CEO", "ETF", "ETP", "SEC", "ERC", "SPL", "BEP", "MC", "AMA", "DB", "US", "CPI", "FED", "THE", "EN"}


def moenter(x):
    return [m for m in dict.fromkeys(re.findall(r"\$([A-Z][A-Z0-9]{1,9})\b", x) + re.findall(r"\(([A-Z0-9]{2,10})\)", x) + re.findall(r"\b([A-Z0-9]{2,10})[-/](?:USDT|USDC|USD|KRW)\b", x)) if m not in UD and not m.isdigit()]


def main():
    K = os.environ.get("KANAL", "BWEnews").split(","); os.makedirs("nyheddata", exist_ok=True); t0 = time.time()

    def en(k):
        f = f"nyheddata/tg_{k}.pkl"
        if os.path.exists(f): return k, pickle.load(open(f, "rb"))
        U = telegram(k, int(os.environ.get("MAKS", "1200"))); pickle.dump(U, open(f, "wb")); return k, U
    with ThreadPoolExecutor(4) as ex:
        for k, U in ex.map(en, K):
            T = [v[0] for v in U.values()]; n = 0
            print("BO", k, len(U), "beskeder fra", time.strftime("%F", time.gmtime(min(T))) if T else "-", "sek", round(time.time() - t0), flush=True)
            for i, (t, x) in sorted(U.items()):
                m = moenter(x)
                if m and len(m) <= 6: n += 1; print("BT", k, int(t), i, ",".join(s for s, r in SLAGS.items() if re.search(r, x, re.I)) or "andet", ",".join(m))
            print("BO", k, "med mønt", n, flush=True)


if __name__ == "__main__":
    main()
